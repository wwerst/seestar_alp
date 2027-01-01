import socket
import json
import time
import base64
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
import threading
import os
import math
import uuid
from time import sleep
import collections
import copy
import itertools
from typing import Optional, Any, TypedDict, NotRequired

import pydash
from blinker import signal
import geomag

import numpy as np
from json import JSONEncoder


import tzlocal
from pyhocon import ConfigFactory

from device.abstract_device import MessageParams, StartStackParams, Schedule
from device.config import Config
from device import horizon
from device import rpc_crypto
from device.version import Version  # type: ignore
from device.motor_reply import motion_reply_ok
from device.scheduler import Exposure
from device.seestar_util import Util
from device.event_callbacks import *

from collections import OrderedDict

from astropy.coordinates import EarthLocation, AltAz
import astropy.units as u


@dataclass
class _GotoCommand:
    """One generation. The first terminal event belongs to this caller."""

    event: str
    terminal: str | None = None
    operation: str | None = None
    cancelled: bool = False


class ThreePPA(TypedDict):
    eq_offset_alt: float
    eq_offset_az: float


class EventState(TypedDict):
    scheduler: Schedule
    threePPA: ThreePPA


class SchedulerItemState(TypedDict):
    type: str
    schedule_item_id: str
    action: str
    target_name: NotRequired[str]
    item_total_time_s: NotRequired[float]
    item_remaining_time_s: NotRequired[float]


class FixedSizeOrderedDict(OrderedDict):
    def __init__(self, *args, maxsize=None, **kwargs):
        self.maxsize = maxsize
        super().__init__(*args, **kwargs)

    def __setitem__(self, key, value):
        if self.maxsize is not None and len(self) >= self.maxsize:
            self.popitem(last=False)  # Remove the oldest item
        super().__setitem__(key, value)


class DequeEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, collections.deque):
            return list(obj)
        return JSONEncoder.default(self, obj)


class Seestar:
    def __new__(cls, *args, **kwargs):
        # print("Create a new instance of Seestar.")
        return super().__new__(cls)

    # <ip_address> <port> <device name> <device num>
    def __init__(
        self,
        logger,
        host: str,
        port: int,
        device_name: str,
        device_num: int,
        is_debug=False,
    ):
        logger.info(
            f"Initialize the new instance of Seestar: {host}:{port}, name:{device_name}, num:{device_num}, is_debug:{is_debug}"
        )

        self.host: str = host
        self.port: int = port
        self.device_name: str = device_name
        self.device_num: int = device_num
        self.site_latitude: float = Config.init_lat
        self.site_longitude: float = Config.init_long
        self.site_elevation: float = 0
        self.ra: float = 0.0
        self.dec: float = 0.0
        self.has_equ_coord: bool = False
        self.is_watch_events: bool = (
            False  # Tracks if device has been started even if it never connected
        )
        self.s: Optional[socket.socket] = None
        self.get_msg_thread: Optional[threading.Thread] = None
        self.heartbeat_msg_thread: Optional[threading.Thread] = None
        self.is_debug: bool = is_debug
        self.response_dict: OrderedDict[int, dict] = FixedSizeOrderedDict(maxsize=100)
        # RPC round-trip-time metering: wall-clock latency (seconds) of each
        # synchronous command, from send to the response landing in
        # response_dict. Lock-free — the sync caller appends one float; the
        # stats reader (rpc_rtt_stats) snapshots + sorts a copy. maxlen bounds
        # memory and makes p50/p95 a rolling window over recent commands.
        self._rtt_samples: collections.deque = collections.deque(maxlen=200)
        self.rtt_count_total: int = 0
        self.logger = logger
        self.is_connected: bool = False
        # PEM key bytes (lazy loaded)
        self._interop_pem: Optional[bytes] = None
        # Socket bytes read during the inline auth handshake, preserved for
        # the receive_message_thread to process once it starts.
        self._auth_leftover: str = ""
        # Firmware 10.03+ whole-message encryption. All three are per-connection:
        # the session keys; (command id, challenge) of the last verify_client;
        # and whether other commands must wait for its reply.
        self._rpc_session: Optional[rpc_crypto.RpcSession] = None
        self._verify_request: Optional[tuple[Any, str]] = None
        self._verify_gate: bool = False
        # Firmware 7.18+ auth is opt-in (interop_pem configured) and self-healing:
        # the socket stays up even while unauthenticated (the event stream flows
        # fine without auth), and the heartbeat loop retries auth until it lands.
        self.is_authenticated: bool = False
        self._last_auth_attempt: float = 0.0
        # Tracks whether THIS connection has ever gotten a sync reply, and how
        # many consecutive sync timeouts have piled up since.  Old pre-auth
        # firmware answers something quickly; firmware that requires auth but
        # isn't authenticated silently ignores every command while still
        # streaming async events, so a connection that has never once gotten a
        # reply back is a strong signal of that -- not just a busy scope (see
        # issue #759: interop_pem missing or wrong looks exactly like this).
        self._connection_had_sync_reply: bool = False
        self._consecutive_sync_timeouts: int = 0
        self._auth_gap_logged: bool = False
        self.is_slewing: bool = False
        self.target_dec: float = 0
        self.target_ra: float = 0
        self.utcdate = time.time()
        self.firmware_ver_int: int = 0

        self.event_callbacks: list[EventCallback] = []

        self.mosaic_thread: Optional[threading.Thread] = None
        self.scheduler_thread: Optional[threading.Thread] = None
        self.schedule: Schedule = {
            "version": 1.0,
            "Event": "Scheduler",
            "schedule_id": str(uuid.uuid4()),
            "list": collections.deque(),
            "state": "stopped",
            "is_stacking_paused": False,
            "is_stacking": False,
            "is_skip_requested": False,
            "current_item_id": "",
            "item_number": 9999,
        }
        self.lock = threading.RLock()
        self._plate_solve_sync_lock = threading.Lock()
        # Serialize admission and state transitions, never socket I/O or
        # waits. Lock order: _admission_lock before event_state_lock.
        self._scheduler_cancelled = threading.Event()
        self._exposure: Exposure | None = None
        self._stack_uncertain = False
        self._goto: _GotoCommand | None = None
        self._goto_waiter = threading.local()
        self._goto_stops = 0
        from device.motion_authority import MotionAuthority

        self._motion = MotionAuthority(self.device_num)
        self._admission_lock = threading.RLock()
        # The Alpaca server is threaded, so concurrent requests reach the send
        # path at once.
        #
        # Command ids: replies are matched by id in response_dict, so every
        # auto-allocated id (from _cmdids) must be unique. A caller may pin its
        # own id instead (the heartbeat's 420, an explicit 0); a pinned id that
        # falls inside the auto range is reserved so the counter skips it.
        # _cmdid_lock makes that skip-or-reserve step atomic.
        self._cmdids = itertools.count(self._FIRST_AUTO_CMDID)
        self._reserved_cmdids: set[int] = set()
        self._cmdid_lock = threading.Lock()
        # _socket_write_lock keeps each message's bytes contiguous on the
        # single scope socket, and guards every close and swap of self.s, so
        # the socket is never closed or replaced mid-sendall. It is held only
        # for that instant -- never across reconnect/re-auth, which waits on
        # the scope.
        self._socket_write_lock = threading.Lock()
        # Single-flight reconnect. _reconnect_leader is the thread running a
        # reconnect (disconnect, connect, firmware handshake), or None. While it
        # is set, ordinary senders wait on _conn_cond (bounded), so no command
        # reaches the scope before the handshake is done. The leader itself and
        # the receive thread (which must keep draining the socket so the
        # handshake reply can arrive) never wait. Neither _socket_write_lock nor
        # _conn_cond is held while taking the other, or across a reconnect.
        self._conn_cond = threading.Condition()
        self._reconnect_leader: Optional[threading.Thread] = None
        self.is_cur_scheduler_item_working: bool = False

        # Guards insertion/removal of top-level event_state keys. IncomingMsgThread
        # inserts a new key for every previously-unseen firmware "Event" name, which
        # can race with get_event_state() iterating the same dict on the ALP request
        # thread (RuntimeError: dictionary changed size during iteration) -- a real,
        # reproducible crash during an active goto's event burst, not just a rare
        # theoretical race. Value-only mutations of already-existing keys don't need
        # this (dict size doesn't change), so most call sites are left as-is.
        self.event_state_lock = threading.Lock()

        self.event_state: dict[str, Any] = {}
        self.update_scheduler_state_obj({}, result=0)

        self.cur_pa_error_x: float = None
        self.cur_pa_error_y: float = None
        self.site_altaz_frame = None

        self.connect_count: int = 0
        self.view_state: dict = {}
        #: Lets readers tell a fresh view from one an earlier request left.
        self.view_state_ts: Optional[float] = None

        # self.event_queue = queue.Queue()
        self.event_queue = collections.deque(maxlen=20)
        self.eventbus = signal(f"{self.device_name}.eventbus")
        self.is_EQ_mode: bool = False  # updated from device state on startup
        self.is_EQ_mode_confirmed: bool = False  # True once read from the device
        # self.trace = MessageTrace(self.device_num, self.port)

    def _load_interop_pem(self) -> None:
        """Load interop PEM key from configured path if available."""
        if self._interop_pem is not None:
            return
        key_path = getattr(Config, "seestar_interop_pem", "")
        if not key_path:
            self.logger.debug("No interop PEM path configured")
            return
        kp = Path(key_path)
        if not kp.is_absolute():
            # make relative to project root (device/..)
            kp = Path(__file__).resolve().parent.parent / kp
        try:
            with open(kp, "rb") as f:
                self._interop_pem = f.read()
                self.logger.info(f"Loaded interop PEM key from {kp}")
        except FileNotFoundError:
            self.logger.warning(f"Interop PEM key not found at {kp}")
            self._interop_pem = None
        except Exception as e:
            self.logger.warning(f"Failed to load interop PEM key at {kp}: {e}")
            self._interop_pem = None

    def _sign_challenge(self, challenge_str: str) -> str:
        """Sign the challenge string using SHA1withRSA and return base64 signature."""
        try:
            from cryptography.hazmat.backends import default_backend
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding
        except Exception:
            self.logger.error(
                "cryptography library not available; install 'cryptography' to enable Seestar authentication"
            )
            raise

        self._load_interop_pem()
        if not self._interop_pem:
            raise Exception("No interop PEM key available for signing")

        private_key = serialization.load_pem_private_key(
            self._interop_pem,
            password=None,
            backend=default_backend(),
        )

        signature = private_key.sign(
            challenge_str.encode("utf-8"), padding.PKCS1v15(), hashes.SHA1()
        )
        return base64.b64encode(signature).decode("utf-8")

    def _auth_rpc_sync(self, method: str, params=None, timeout: float = 8.0):
        """Send one RPC and read its reply directly off the socket.

        authenticate() runs inline from reconnect(), which is called *before*
        start_watch_thread() starts the receive_message_thread.  During the
        handshake nothing is draining the socket, so send_message_param_sync()
        (which waits on response_dict, populated only by the receive thread)
        can never see the reply and always times out.  We therefore read the
        socket ourselves here.  Any other lines seen while waiting (unsolicited
        events, etc.) are preserved in self._auth_leftover, in order, so the
        receive thread can process them once it starts.
        """
        msg: dict[str, Any] = {"id": None, "method": method}
        if params is not None:
            msg["params"] = params
        cur_cmdid, sent = self._send_json(msg)
        if not sent:
            return None

        # When the receive thread is already draining the socket (mid-session
        # re-auth from the heartbeat loop or send_message error recovery),
        # reading the socket here too would race it: each byte goes to exactly
        # one reader, so events could be stranded in _auth_leftover (which the
        # receive thread only drains once, at startup) and a single JSON line
        # could be torn between the two readers.  Wait on response_dict instead,
        # which the receive thread populates.
        # (If we ARE the receive thread — its socket-error recovery path calls
        # reconnect() — nobody else is reading, so fall through to the raw read.)
        rx_thread = self.get_msg_thread
        if (
            rx_thread is not None
            and rx_thread.is_alive()
            and rx_thread is not threading.current_thread()
        ):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if cur_cmdid in self.response_dict:
                    return self.response_dict[cur_cmdid]
                time.sleep(0.1)
            return None

        with self._socket_write_lock:
            sock = self.s
        prev_timeout = sock.gettimeout() if sock else None
        deadline = time.monotonic() + timeout
        buf = self._auth_leftover  # unprocessed bytes (may hold a partial line)
        carry = ""  # complete, non-matching lines to hand back to the reader
        self._auth_leftover = ""
        try:
            if sock:
                sock.settimeout(1.0)
            while time.monotonic() < deadline:
                # During a mid-session re-auth (e.g. reconnect from the
                # heartbeat thread) the receive thread is already running and
                # may consume our reply into response_dict before we can read
                # it off the socket.  Accept it from either place.
                if cur_cmdid in self.response_dict:
                    self._auth_leftover = carry + buf
                    return self.response_dict[cur_cmdid]
                while "\r\n" in buf:
                    line, buf = buf.split("\r\n", 1)
                    parsed = None
                    if line.strip():
                        try:
                            parsed = json.loads(self._decode_line(line))
                        except Exception:
                            parsed = None
                    if (
                        isinstance(parsed, dict)
                        and parsed.get("id") == cur_cmdid
                        and "Event" not in parsed
                    ):
                        self._auth_leftover = carry + buf
                        self._on_verify_reply(parsed)
                        return parsed
                    carry += line + "\r\n"
                try:
                    chunk = sock.recv(1024 * 60) if sock else b""
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
        finally:
            if sock and prev_timeout is not None:
                try:
                    sock.settimeout(prev_timeout)
                except OSError:
                    pass  # closed underneath us by a reconnect
            if not self._auth_leftover:
                self._auth_leftover = carry + buf
        return None

    def authenticate(self) -> bool:
        """Perform 2-step authentication expected by firmware 7.18+.

        Returns True if authentication succeeded.
        """
        # Buffer used to carry socket bytes read during the handshake over to
        # the receive_message_thread (started after reconnect() returns).
        # Inline auth runs right after a fresh socket was created, so any
        # leftover from a previous connection is stale — discard it rather
        # than replaying possibly-partial old-session bytes into the new
        # stream.  (Heartbeat-driven retries never populate this buffer: with
        # the receive thread running, _auth_rpc_sync waits on response_dict
        # instead of reading the socket.)
        self._auth_leftover = ""
        try:
            self.logger.debug("Requesting authentication challenge (get_verify_str)")
            resp = self._auth_rpc_sync("get_verify_str")
            challenge_str = ""
            if isinstance(resp, dict) and isinstance(resp.get("result"), dict):
                challenge_str = resp["result"].get("str", "")

            if not challenge_str:
                # debug: the busy-scope case repeats on every throttled retry;
                # reconnect() already warns once per connection.
                self.logger.debug(
                    f"No auth challenge yet (scope busy?); will retry. response={resp}"
                )
                return False

            self.logger.debug("Signing challenge and sending verify_client")
            signed = self._sign_challenge(challenge_str)
            verify_params = {"sign": signed, "data": challenge_str}
            verify_resp = self._auth_rpc_sync("verify_client", verify_params)

            # Accept either result==0 or code==0 depending on firmware responses.
            # Firmware 9.75+ (app 3.4.0) replies with result={"key_envelope":
            # {...}} (the wrapped session key for its encrypted-RPC layer)
            # instead of result==0; success is then signalled by code==0.
            ok = False
            has_envelope = False
            if isinstance(verify_resp, dict):
                result = verify_resp.get("result", verify_resp.get("code", -1))
                if result == 0:
                    ok = True
                elif (
                    isinstance(result, dict)
                    and "key_envelope" in result
                    and verify_resp.get("code", 0) == 0
                ):
                    ok = True
                    has_envelope = True

            if not ok:
                self.logger.warning(f"verify_client failed: {verify_resp}")
                return False

            # The envelope is only ever returned for a client the device has
            # just verified, and pi_is_verified on 9.75+ also reflects the
            # unit's hardware/licence check rather than this client, so it can
            # read false for a verified connection.  Don't second-guess it.
            if has_envelope:
                if (
                    rpc_crypto.wants_message_crypto(verify_resp["result"])
                    and self._rpc_session is None
                ):
                    self.logger.error(
                        f"{self.device_name}: the scope requires encrypted commands "
                        "but its session key could not be unwrapped -- check that "
                        "interop_pem is the key for this firmware."
                    )
                    return False
                self.logger.info("Authentication successful")
                return True

            # sanity check
            try:
                verified = self._auth_rpc_sync("pi_is_verified")
                result_val = (
                    verified.get("result") if isinstance(verified, dict) else None
                )
                # Firmware returns result: True (boolean) directly, not {"is_verified": true}
                if isinstance(result_val, bool):
                    is_verified = result_val
                elif isinstance(result_val, dict):
                    is_verified = result_val.get("is_verified", False)
                else:
                    is_verified = False
                if not is_verified:
                    self.logger.warning(
                        f"Device did not report verified after verify_client: {verified}"
                    )
                    return False
            except Exception:
                # If we cannot check, consider auth successful because verify_client succeeded
                self.logger.debug("pi_is_verified check failed (non-fatal)")

            self.logger.info("Authentication successful")
            return True
        except Exception as e:
            self.logger.warning(f"Authentication error: {e}")
            return False
        finally:
            # No reply, or an unusable one: stop holding commands back.
            self._end_verify()

    # Sent in plaintext even on an encrypted connection, and never held back.
    _PLAINTEXT_METHODS = frozenset({"get_verify_str", "verify_client"})
    # Longest a command waits for the verify_client reply (_auth_rpc_sync's
    # timeout plus slack).
    _VERIFY_WAIT_S = 10.0

    def _end_verify(self) -> None:
        self._verify_gate = False

    def _on_verify_reply(self, parsed: dict) -> None:
        """Install the session keys if ``parsed`` answers our verify_client.

        Called by whichever code reads the socket, before it looks at the next
        line: on firmware 10.03 that line is already encrypted.
        """
        request = self._verify_request
        if request is None or parsed.get("id") != request[0] or "Event" in parsed:
            return
        session = None
        result = parsed.get("result")
        if parsed.get("code", 0) == 0 and rpc_crypto.wants_message_crypto(result):
            try:
                self._load_interop_pem()
                session = rpc_crypto.RpcSession.from_envelope(
                    self._interop_pem, request[1], result["key_envelope"]
                )
            except Exception as e:
                self.logger.warning(f"Could not set up encrypted RPC: {e}")
        with self._socket_write_lock:
            # Unchanged unless the socket was retired or a new verify was sent.
            if self._verify_request is request:
                self._rpc_session = session
                self._verify_request = None
                self._verify_gate = False

    def _decode_line(self, line: str) -> str:
        """Decrypt one received line if it is encrypted. Plaintext lines (all of
        older firmware, and a few 10.03 replies) pass through."""
        if not line.startswith(rpc_crypto.PREFIX):
            return line
        session = self._rpc_session
        if session is None:
            raise rpc_crypto.RpcCryptoError("encrypted message without a session")
        return session.decrypt(line)

    # Minimum seconds between auth attempts. A busy scope keeps timing out
    # get_verify_str (~10s each); throttle so we don't hammer while waiting for
    # it to go idle, but stay responsive enough to authenticate at the first gap.
    _AUTH_RETRY_INTERVAL_S = 10.0

    def _maybe_authenticate(self) -> None:
        """Best-effort, self-healing firmware auth, driven by the heartbeat loop.

        Never disconnects: an unauthenticated socket still carries the event
        stream, so a busy scope that can't answer get_verify_str yet is simply
        retried later (throttled) rather than dropped. No-op when no interop PEM
        is configured (auth is opt-in) or once already authenticated.
        """
        if self.is_authenticated:
            return
        if not getattr(Config, "seestar_interop_pem", ""):
            return
        now = time.time()
        if now - self._last_auth_attempt < self._AUTH_RETRY_INTERVAL_S:
            return
        with self._conn_cond:
            if self._reconnect_leader is not None:
                return  # a reconnect is handshaking; it authenticates
            sock = self.s
        self._last_auth_attempt = now
        # debug level: this repeats every retry interval while the scope is
        # busy, which can be a multi-hour imaging session.
        self.logger.debug("Attempting firmware authentication")
        # No reconnect leadership here: this socket already carries traffic, and
        # a busy scope can stall get_verify_str for ~8 s of every retry interval.
        # Ordinary commands keep going out meanwhile, as they did before the
        # retry. Only a fresh socket (reconnect) holds commands back for auth.
        try:
            ok = self.authenticate()
        except Exception as e:
            # authenticate() already guards its own errors; this is a last-resort
            # net so a surprise never takes down the heartbeat loop or the socket.
            self.logger.warning(
                f"Authentication attempt raised (staying connected, will retry): {e}"
            )
            ok = False
        if not ok:
            self.logger.debug(
                "Firmware authentication still busy; staying connected, will retry"
            )
        elif self._publish_authenticated(sock):
            self.logger.info("Firmware authentication succeeded")
        else:
            # The socket was retired or replaced mid-handshake; a reconnect
            # authenticates the new one itself.
            self.logger.debug("Socket replaced during authentication; not reusing it")

    def _publish_authenticated(self, sock: Optional[socket.socket]) -> bool:
        """Mark the connection authenticated if ``sock`` is still the current
        socket. Checked and set under ``_socket_write_lock``, the lock every
        retire/disconnect path resets auth state under, so a socket retired
        after a successful handshake can never be reported authenticated."""
        with self._socket_write_lock:
            if sock is None or self.s is not sock:
                return False
            self.is_authenticated = True
            return True

    # scheduler state example: {"state":"working", "schedule_id":"abcdefg",
    #       "result":0, "error":"dummy error",
    #       "cur_schedule_item":{   "type":"mosaic", "schedule_item_GUID":"abcde", "state":"working",
    #                               "stack_status":{"target_name":"test_target", "stack_count": 23, "rejected_count": 2},
    #                               "item_elapsed_time_s":123, "item_remaining_time":-1}
    #       }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(host={self.host}, port={self.port})"

    def get_name(self) -> str:
        return self.device_name

    def update_scheduler_state_obj(self, item_state: SchedulerItemState, result=0):
        self.event_state["scheduler"] = {
            "Event": "Scheduler",
            "schedule_id": self.schedule["schedule_id"],
            "state": self.schedule["state"],
            "item_number": self.schedule["item_number"],
            "cur_scheduler_item": item_state,
            "is_stacking": self.schedule["is_stacking"],
            "is_stacking_paused": self.schedule["is_stacking_paused"],
            "result": result,
        }
        self.logger.info(f"scheduler event state: {self.event_state['scheduler']}")

    def heartbeat(self):
        # The firmware closes a LAN connection after 15 s without received
        # bytes; the spec's recommended keepalive is test_connection.
        # scope_get_equ_coord is used instead because its reply keeps
        # self.ra/self.dec current for the Alpaca RightAscension/Declination
        # properties, so one request serves both purposes. Tradeoff: it is a
        # live mount read relayed to the guider, and repeated read failures
        # there can stop capture or mark the mount disconnected (seestar-spec,
        # scope_get_ra_dec, READ).
        self.json_message("scope_get_equ_coord", id=420)

    def send_message(self, data):
        from device.motion_authority import motion_kind

        try:
            owner = self._motion.capture()
            message = self._parse_outgoing(data)
            kind = motion_kind(message)
            for attempt in (1, 2):
                if not self._wait_for_reconnect():
                    return False
                # The check and the write share the lock, so a close or swap of
                # self.s cannot land between them.
                # Fork trace: every non-heartbeat command at INFO. The firmware
                # handshake (challenge signature / key envelope) stays at DEBUG so
                # auth material never lands in the persistent log.
                if '"id": 420' in data or any(
                    f'"{m}"' in data for m in self._AUTH_METHODS
                ):
                    self.logger.debug(f"sending: {data}")
                else:
                    self.logger.info(
                        f"[{self.device_name}] scope send: {data.rstrip()}"
                    )
                failure: Optional[OSError] = None
                method = message.get("method")
                deadline = time.monotonic() + self._VERIFY_WAIT_S
                while True:
                    with self._socket_write_lock, self._motion.lock:
                        if kind and not self._motion.allowed(kind, owner):
                            self.logger.warning(
                                "Refusing stale or locked-out %s", method
                            )
                            return False
                        sock = self.s
                        held = (
                            sock is not None
                            and self._verify_gate
                            and method not in self._PLAINTEXT_METHODS
                        )
                        if sock is not None and not held:
                            try:
                                # Encrypt under the lock: the scope rejects a
                                # message whose counter arrives out of order.
                                payload = data
                                if method == "verify_client":
                                    params = message.get("params") or {}
                                    self._verify_request = (
                                        message.get("id"),
                                        params.get("data", ""),
                                    )
                                    self._verify_gate = True
                                elif (
                                    self._rpc_session is not None
                                    and method not in self._PLAINTEXT_METHODS
                                ):
                                    payload = (
                                        self._rpc_session.encrypt(data.rstrip("\r\n"))
                                        + "\r\n"
                                    )
                                sock.sendall(
                                    payload.encode()
                                )  # TODO: would utf-8 or unicode_escaped help here
                                if kind in ("jog", "stop"):
                                    self._motion.note_velocity_write(kind, message)
                                return True
                            except OSError as e:
                                # Retire the socket before releasing the lock, so
                                # no waiting writer can append to a half-written
                                # stream.
                                failure = e
                                self._retire_socket_locked(sock)
                    if not held:
                        break
                    # The receive thread must not wait: it reads the reply.
                    if (
                        threading.current_thread() is self.get_msg_thread
                        or time.monotonic() >= deadline
                    ):
                        self.logger.warning(
                            f"Not sent while authenticating: {data.strip()}"
                        )
                        return False
                    time.sleep(0.05)
                if sock is None:
                    # Another writer may have just retired a failed socket. Join
                    # its single-flight reconnect and retry, rather than drop
                    # the command.
                    if attempt == 1 and self.is_watch_events and self.reconnect():
                        continue
                    self.logger.warning("socket not initialized!")
                    time.sleep(3)
                    return False
                # The write failed, possibly after part of the message went out.
                # That socket was retired under the lock; never write to it again.
                self.logger.debug(f"Send socket error: {failure}")
                if not (self.is_watch_events and self.reconnect()):
                    return False
                if kind or isinstance(failure, socket.timeout):
                    # A timed-out write may have reached the scope in part, so
                    # report the failure rather than resend a possible duplicate.
                    return False
            return False
        except Exception:
            self.logger.error("General error trying to send message: %s", data)
            return False

    @staticmethod
    def _parse_outgoing(data: str) -> dict:
        try:
            message = json.loads(data)
        except ValueError:
            return {}
        return message if isinstance(message, dict) else {}

    def socket_force_close(self) -> None:
        with self._socket_write_lock:
            self._rpc_session = None
            self._verify_request = None
            self._verify_gate = False
            sock, self.s = self.s, None
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def _reset_connection_state(self) -> None:
        """Per-connection state. A fresh socket must re-authenticate, and gets a
        fresh chance before the auth-gap warning fires."""
        self.is_connected = False
        self.is_authenticated = False
        self._rpc_session = None
        self._verify_request = None
        self._verify_gate = False
        self._connection_had_sync_reply = False
        self._consecutive_sync_timeouts = 0
        self._auth_gap_logged = False
        # Mount mode is per-connection too: the user can switch Alt/Az <-> EQ
        # while the scope is powered off, so a reconnect must re-confirm it
        # rather than keep reporting the previous session's mode.
        with self.event_state_lock:
            self.is_EQ_mode = False
            self.is_EQ_mode_confirmed = False

    def _retire_socket_locked(self, sock: socket.socket) -> None:
        """Retire ``sock``; the caller holds ``_socket_write_lock``. Connection
        state is reset only if it is still the current socket; a reconnect may
        have replaced it."""
        if self.s is sock:
            self.s = None
            self._reset_connection_state()
        try:
            sock.close()
        except Exception:
            pass

    def _drop_socket(self, sock: socket.socket) -> None:
        """Retire ``sock``, a dead or poisoned socket."""
        with self._socket_write_lock:
            self._retire_socket_locked(sock)

    def disconnect(self) -> None:
        # Reset and close in one step under the write lock, so a concurrent
        # auth publish (_publish_authenticated) lands either before the reset
        # or sees the socket gone.
        with self._socket_write_lock:
            self._reset_connection_state()
            sock, self.s = self.s, None
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def send_udp_intro(self) -> None:
        # {"id":1,"method":"scan_iscope","params":""}
        sock = None
        try:
            # Create a UDP socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            udp_port = 4720
            # Enable broadcast option
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(1.0)  # Timeout in seconds

            addr = (self.host, udp_port)
            # Send the message to the broadcast address
            message = {"id": 1, "method": "scan_iscope", "params": ""}
            message_payload = json.dumps(message).encode()
            self.logger.info(
                f"UDP: Sending broadcast message: {message_payload} on port {udp_port}"
            )
            sock.sendto(message_payload, addr)

            while True:
                try:
                    # Listen for incoming messages
                    data, addr = sock.recvfrom(1024)  # Buffer size is 1024 bytes
                    self.logger.info(
                        f"UDP: Received message from {addr}: {data.decode()}"
                    )
                except socket.timeout:
                    self.logger.info("UDP: No more responses received.")
                    break

        except Exception as e:
            self.logger.info(f"Error sending broadcast message: {e}")

        finally:
            if sock is not None:
                sock.close()

    # How long an ordinary caller waits for an in-flight reconnect (connect plus
    # the firmware handshake, up to ~25 s) before giving up.
    _RECONNECT_WAIT_S = 45.0

    def _wait_for_reconnect(self) -> bool:
        """Wait (bounded) while another thread's reconnect is in flight.

        Returns True when the socket may be used. False means the wait timed out,
        or the caller is the receive thread, which must never block here: it has
        to keep reading the handshake reply.
        """
        me = threading.current_thread()
        deadline = time.monotonic() + self._RECONNECT_WAIT_S
        with self._conn_cond:
            while self._reconnect_leader is not None:
                if self._reconnect_leader is me:
                    return True
                remaining = deadline - time.monotonic()
                if me is self.get_msg_thread or remaining <= 0:
                    return False
                self._conn_cond.wait(remaining)
            return True

    def reconnect(self, wait: bool = True) -> bool:
        """Bring the scope connection up, single-flight.

        One thread at a time (the leader) disconnects, opens a new socket and runs
        the firmware handshake. A caller that finds a reconnect already in flight
        waits for it (bounded) when ``wait`` is set, and otherwise returns False
        at once. The receive thread passes wait=False: it must keep draining the
        socket so the leader's handshake reply can arrive.
        """
        me = threading.current_thread()
        with self._conn_cond:
            leader = self._reconnect_leader
            if leader is me:
                return self.is_connected
            if leader is None:
                if self.is_connected:
                    return True
                self._reconnect_leader = me
        if leader is not None:
            if not wait:
                return False
            return self._wait_for_reconnect() and self.is_connected
        try:
            return self._connect_and_authenticate()
        finally:
            with self._conn_cond:
                self._reconnect_leader = None
                self._conn_cond.notify_all()

    def _connect_and_authenticate(self) -> bool:
        """Leader-only body of reconnect(). Runs with no lock held: the receive
        thread keeps reading while the handshake waits for its reply."""
        try:
            self.logger.info(f"RECONNECTING {self.device_name}")
            self.disconnect()

            # send a udp message to satisfy seestar's guest mode to gain control properly
            self.send_udp_intro()

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.settimeout(Config.timeout)
                sock.connect((self.host, self.port))
            except Exception:
                sock.close()
                raise
            # Published only once connected. Ordinary senders are held back until
            # the handshake below finishes, so no command reaches the scope early.
            with self._socket_write_lock:
                self.s = sock
            self.is_connected = True
            # If an interop PEM key is configured, attempt firmware 7.18+ auth
            # inline so a fresh connection is authenticated before
            # start_watch_thread() issues get_device_state etc.  Failure is
            # non-fatal: a busy scope (mid-imaging) can stall get_verify_str,
            # and an unauthenticated socket still carries the event stream, so
            # closing the socket here would trade a working-but-unauthenticated
            # connection for a connect -> auth-fail -> disconnect loop that
            # kills live telemetry.  Stay connected and let the heartbeat loop
            # retry via _maybe_authenticate() once the scope idles.
            try:
                if getattr(Config, "seestar_interop_pem", ""):
                    if self.authenticate():
                        # Only if this socket survived the handshake.
                        self._publish_authenticated(sock)
                    else:
                        # Scope is likely busy; throttle the heartbeat retry so
                        # we don't immediately stall on another handshake.
                        self._last_auth_attempt = time.time()
                        self.logger.warning(
                            "Authentication failed after connect; staying connected, will retry from heartbeat"
                        )
            except Exception as e:
                self._last_auth_attempt = time.time()
                self.logger.warning(
                    f"Authentication raised after connect (staying connected, will retry): {e}"
                )
            return self.is_connected
        except Exception:
            self.socket_force_close()
            self.is_connected = False
            sleep(1)
            return False

    def get_socket_msg(self) -> str | None:
        with self._socket_write_lock:
            sock = self.s
        try:
            if sock is None:
                if self._reconnect_leader is not None:
                    # A reconnect is installing the socket; the reader loops back.
                    return None
                # No socket and nobody reconnecting. Once the heartbeat thread
                # runs, wait quietly for its backed-off reconnect. Before that
                # (it starts only after the initial sync call returns or times
                # out), nothing else retries: a drop that hit during another
                # thread's reconnect, which then gave up, would sit unrecovered
                # (issue #798). So reconnect from here until the heartbeat
                # takes over; the sleep below still paces failed attempts.
                heartbeat = self.heartbeat_msg_thread
                if (
                    self.is_watch_events
                    and (heartbeat is None or not heartbeat.is_alive())
                    and self.reconnect(wait=False)
                    and self.s is not None
                ):
                    return None
                self.logger.debug("socket not initialized!")
                time.sleep(3)
                return None
            data = sock.recv(1024 * 60)  # comet data is >50kb
        except socket.timeout:
            self.logger.warning("Socket timeout")
            return None
        except socket.error as e:
            # todo : no route to host...
            self.logger.debug(f"Read socket error: {e}")
            self._drop_socket(sock)
            # Returns at once if another thread is already reconnecting; the
            # reader then picks up the new socket on its next loop.
            if self.is_watch_events:
                self.reconnect(wait=False)
            return None

        data = data.decode("utf-8")
        if len(data) == 0:
            # Peer closed the socket: treat it as a disconnect
            # (drop + reconnect) instead of spinning on a dead
            # socket that still reads as connected.
            self.logger.debug("peer closed the scope socket")
            self._drop_socket(sock)
            if self.is_watch_events:
                self.reconnect(wait=False)
            return None

        return data

    def update_equ_coord(self, parsed_data):
        if parsed_data["method"] == "scope_get_equ_coord" and "result" in parsed_data:
            data_result = parsed_data["result"]
            self.ra = float(data_result["ra"])
            self.dec = float(data_result["dec"])
            self.has_equ_coord = True

    def update_view_state(self, parsed_data):
        if parsed_data["method"] == "get_view_state" and "result" in parsed_data:
            view = parsed_data["result"].get("View")
            if view:
                with self.lock:
                    self.view_state = view
                    self.view_state_ts = time.monotonic()
            # else:
            #    self.view_state = {}

    def heartbeat_message_thread_fn(self) -> None:
        while self.is_watch_events:
            threading.current_thread().last_run = datetime.now()

            if not self.is_connected and not self.reconnect():
                sleep(5)
                continue

            # Auth failure never drops the socket; if the inline attempt in
            # reconnect() couldn't land (scope busy), retry here, throttled,
            # until the scope goes idle.
            self._maybe_authenticate()
            self.heartbeat()
            time.sleep(3)

    def request_plate_solve_for_BPA(self) -> None:
        # wait 1s before making the request to ease congestion
        time.sleep(1)
        tmp = self.send_message_param_sync({"method": "start_solve"})
        self.logger.info(f"requested plate solve for BPA: {tmp}")

    def request_plate_solve_sync(self, timeout_s: float = 60.0) -> dict:
        """Run the firmware's onboard plate solver and return the result.

        Sends ``start_solve`` and waits for the page-level ``PlateSolve``
        ``complete`` event that carries the ``ra_dec`` / ``fov`` /
        ``angle`` / ``star_number`` payload. The trailing top-level
        ``complete`` event has no result attached, which is why we
        filter on the ``result`` key rather than relying on
        ``event_state["PlateSolve"]``.

        Serialized via ``_plate_solve_sync_lock`` so concurrent callers
        cannot have their waits satisfied by another caller's completion
        event.
        """
        if not self._plate_solve_sync_lock.acquire(timeout=float(timeout_s)):
            raise RuntimeError(
                f"plate solve busy: another request did not complete within {timeout_s:.0f}s"
            )
        try:
            done = threading.Event()
            holder: dict = {}

            def _on_event(sender, **_kw):
                if not isinstance(sender, dict) or sender.get("Event") != "PlateSolve":
                    return
                state = sender.get("state")
                if (
                    state == "complete"
                    and isinstance(sender.get("result"), dict)
                    and "ra_dec" in sender["result"]
                ):
                    holder["result"] = sender["result"]
                    done.set()
                elif state == "fail":
                    holder["error"] = (
                        sender.get("error") or f"code {sender.get('code')}"
                    )
                    done.set()

            self.eventbus.connect(_on_event)
            try:
                ack = self.send_message_param_sync({"method": "start_solve"})
                if isinstance(ack, dict) and ack.get("code") not in (None, 0):
                    raise RuntimeError(f"start_solve rejected by firmware: {ack}")
                if not done.wait(timeout=float(timeout_s)):
                    raise RuntimeError(
                        f"plate solve did not complete within {timeout_s:.0f}s"
                    )
                if "error" in holder:
                    raise RuntimeError(f"plate solve failed: {holder['error']}")
                return holder["result"]
            finally:
                try:
                    self.eventbus.disconnect(_on_event)
                except Exception:
                    pass
        finally:
            self._plate_solve_sync_lock.release()

    def receive_message_thread_fn(self) -> None:
        # Pick up any bytes read during inline authentication (the handshake
        # runs before this thread starts), so events streamed during auth
        # aren't lost.
        msg_remainder = self._auth_leftover
        self._auth_leftover = ""
        while self.is_watch_events:
            threading.current_thread().last_run = datetime.now()
            # print("checking for msg")
            data = self.get_socket_msg()
            # get_socket_msg() may have reconnected on this thread, in which case
            # the handshake read the new socket itself and parked whatever else
            # arrived in _auth_leftover. Only this thread reads the socket now,
            # so nobody else touches it. Those bytes come from the new socket, so
            # any partial line still held from the old one is dropped.
            leftover, self._auth_leftover = self._auth_leftover, ""
            if leftover:
                msg_remainder = leftover
            if data or leftover:
                msg_remainder += data or ""
                first_index = msg_remainder.find("\r\n")

                while first_index >= 0:
                    first_msg = msg_remainder[0:first_index]
                    msg_remainder = msg_remainder[first_index + 2 :]
                    try:
                        first_msg = self._decode_line(first_msg)
                    except rpc_crypto.RpcCryptoError as e:
                        self.logger.warning(f"Dropping unreadable message: {e}")
                        first_index = msg_remainder.find("\r\n")
                        continue
                    try:
                        parsed_data = json.loads(first_msg)
                    except Exception as e:
                        self.logger.exception(e)
                        # We just bail for now...
                        break

                    if "jsonrpc" in parsed_data:
                        # {"jsonrpc":"2.0","Timestamp":"9507.244805160","method":"scope_get_equ_coord","result":{"ra":17.093056,"dec":34.349722},"code":0,"id":83}
                        # Auth replies (challenge / key envelope) stay out of the INFO log.
                        recv_method = parsed_data.get("method")
                        if (
                            recv_method != "scope_get_equ_coord"
                            and recv_method not in self._AUTH_METHODS
                        ):
                            self.logger.info(
                                f"[{self.device_name}] scope recv: {parsed_data}"
                            )
                        if parsed_data["method"] == "scope_get_equ_coord":
                            self.update_equ_coord(parsed_data)
                        if parsed_data["method"] == "get_view_state":
                            self.update_view_state(parsed_data)
                        # Refresh the cached mount mode from EVERY get_device_state
                        # reply (sync, async, reauth wait, late after a sync
                        # timeout), before publishing it below so a sync waiter
                        # that wakes on response_dict already sees the update.
                        if parsed_data["method"] == "get_device_state":
                            self._update_eq_mode_from_device_state(parsed_data)
                        self._on_verify_reply(parsed_data)
                        # keep a running queue of last 100 responses for sync call results
                        self.response_dict[parsed_data["id"]] = parsed_data

                    elif "Event" in parsed_data:
                        # add parsed_data
                        self.event_queue.append(parsed_data)
                        self.eventbus.send(parsed_data)

                        # xxx: make this a common method....
                        if Config.log_events_in_info:
                            self.logger.info(f"received : {parsed_data}")
                        else:
                            self.logger.debug(f"received : {parsed_data}")
                        event_name = parsed_data["Event"]
                        self._record_event(event_name, parsed_data)

                        # {'Event': 'EqModePA', 'Timestamp': '740.411562378', 'state': 'working', 'lapse_ms': 0, 'route': []}
                        # {'Event': 'EqModePA', 'Timestamp': '6359.231750447', 'state': 'fail', 'error': 'fail to operate', 'code': 207, 'lapse_ms': 80471, 'route': []}
                        # {'Event': 'EqModePA', 'Timestamp': '876.787472028', 'state': 'complete', 'lapse_ms': 80653, 'total': 2.256415, 'x': -1.041047, 'y': -2.001906, 'route': []}
                        # Firmware sends a SECOND "complete" event after the
                        # gyro-assist follow-up phase that carries no x/y at
                        # all, e.g. {'Event': 'EqModePA', 'state': 'complete',
                        # 'lapse_ms': 22437, 'route': []} - keep the
                        # previously measured pa_error in that case instead
                        # of crashing or clobbering it.

                        if event_name == "EqModePA" and "state" in parsed_data:
                            if parsed_data["state"] == "working":
                                self.cur_pa_error_x = None
                                self.cur_pa_error_y = None
                            elif parsed_data["state"] == "fail":
                                self.cur_pa_error_x = None
                                self.cur_pa_error_y = None
                            elif parsed_data["state"] == "complete":
                                if "x" in parsed_data and "y" in parsed_data:
                                    self.cur_pa_error_x = parsed_data["x"]
                                    self.cur_pa_error_y = parsed_data["y"]
                        elif (
                            event_name == "Simu_Stack"
                        ):  # The stack event is normally received in the imaging code, but the simulator will send them here
                            # Stack event is used to update the stack status from the simulator
                            with self.event_state_lock:
                                if "stack_status" in parsed_data:
                                    self.event_state["Stack"] = {
                                        "Event": "Stack",
                                        "stacked_frame": parsed_data["stacked_frame"],
                                        "dropped_frame": parsed_data["dropped_frame"],
                                    }
                                self.event_state.pop(
                                    "Simu_Stack", None
                                )  # Remove the Simu_Stack event to avoid confusion

                        for cb in self.event_callbacks:
                            if (
                                event_name in cb.fireOnEvents()
                                or "event_*" in cb.fireOnEvents()
                            ):
                                cb.eventFired(self, parsed_data)
                        # else:
                        #    self.logger.debug(f"Received event {event_name} : {data}")

                    first_index = msg_remainder.find("\r\n")
            time.sleep(0.1)

    # Auto-allocated command ids start here. The ids callers pin themselves
    # (the heartbeat's 420, an explicit 0) sit below it.
    _FIRST_AUTO_CMDID = 10000

    def _claim_cmdid(self, requested: Any) -> Any:
        """Return the command id to send.

        ``requested`` None gets the next auto id, skipping any id a caller has
        pinned. Otherwise the caller's own id is used as-is (0 included); one
        inside the auto range is reserved so the counter never hands it out.
        """
        with self._cmdid_lock:
            if requested is None:
                cmdid = next(self._cmdids)
                while cmdid in self._reserved_cmdids:
                    cmdid = next(self._cmdids)
                return cmdid
            if isinstance(requested, int) and requested >= self._FIRST_AUTO_CMDID:
                self._reserved_cmdids.add(requested)
        # A reply already stored under a pinned id answers an earlier message
        # (the heartbeat re-sends 420 every few seconds). Drop it, so a sync
        # caller waits for the reply to this message instead of returning that.
        self.response_dict.pop(requested, None)
        return requested

    def _send_json(self, data: dict[str, Any]) -> tuple[int, bool]:
        """Stamp a command id into ``data`` (see _claim_cmdid) and write it to
        the scope. Returns (id, sent)."""
        data["id"] = self._claim_cmdid(data.get("id"))
        sent = self.send_message(json.dumps(data) + "\r\n")
        return data["id"], sent

    def json_message(self, instruction: str, **kwargs):
        self._send_json({"id": None, "method": instruction, **kwargs})

    def send_message_param(self, data: MessageParams) -> int:
        data = self.transform_message_for_verify(data)
        cur_cmdid, sent = self._send_json(data)
        if sent is False:
            return -1
        return cur_cmdid

    def should_inject_verify(self) -> bool:
        firmware_ver_int = getattr(self, "firmware_ver_int", 0)
        return Config.verify_injection and (
            firmware_ver_int == 0 or firmware_ver_int > 2582
        )

    # Methods used for the auth handshake itself must never have ["verify"] injected
    _AUTH_METHODS = frozenset({"get_verify_str", "verify_client", "pi_is_verified"})

    def transform_message_for_verify(self, data: MessageParams) -> MessageParams:
        data = copy.deepcopy(data)
        if not self.should_inject_verify() or data.get("method") in self._AUTH_METHODS:
            return data
        else:
            if "params" in data:
                existing_params = data.get("params")

                if isinstance(existing_params, dict):
                    # Firmware 7.06+ (2706+) rejects verify injected into dict params:
                    #   - {"verify": true} inside the dict → code 109 "unexpected param"
                    #   - [dict, "verify"] list-wrap → code 107 "expected object param"
                    # The device is SSL-authenticated (is_verified: True) so dict-param
                    # commands don't need verify at all on 7.06+.
                    if getattr(self, "firmware_ver_int", 0) >= 2706:
                        return data
                    if "verify" not in existing_params:
                        existing_params["verify"] = True
                    data["params"] = existing_params
                    return data

                if isinstance(existing_params, list):
                    # Positional params (e.g. scope_goto's [ra, dec] before task 2,
                    # set_control_value's ["gain", value]) must stay a flat list with
                    # "verify" appended. Wrapping them in another list (e.g.
                    # [[ra, dec], "verify"]) makes firmware >= 2706 reject the whole
                    # payload as "expected float/object param" (code 107/108).
                    if existing_params and existing_params[-1] == "verify":
                        return data
                    data["params"] = existing_params + ["verify"]
                else:
                    data["params"] = [existing_params, "verify"]
            else:
                data["params"] = ["verify"]

        return data

    def shut_down_thread(self, data):
        self.play_sound(13)
        self.mark_op_state("ScopeHome", "working")
        response = self.send_message_param_sync({"method": "scope_park"})
        self.logger.info(f"Parking before shutdown...{response}")
        result = self.wait_end_op("ScopeHome")
        self.logger.info(f"Parking result...{result}")
        self.logger.info(
            f"About to send shutdown or reboot command to Seestar...{response}"
        )
        self.send_message_param(data)

    def send_message_param_sync(self, data: MessageParams):
        if data["method"] == "pi_shutdown" or data["method"] == "pi_reboot":
            threading.Thread(
                name=f"shutdown-thread:{self.device_name}",
                target=lambda: self.shut_down_thread(data),
            ).start()
            return {
                "method": data["method"],
                "result": "Sent command async for these types of commands.",
            }
        else:
            cur_cmdid = self.send_message_param(data)
            if cur_cmdid == -1:
                return {
                    "method": data["method"],
                    "error": "Motion command not confirmed by writer",
                    "unconfirmed": True,
                }

        start = time.time()
        last_slow = start
        while cur_cmdid not in self.response_dict:
            now = time.time()
            if now - last_slow > 2:
                elapsed = now - start
                last_slow = now
                if elapsed > 10:
                    self.logger.error(
                        f"Failed to wait for message response.  {elapsed} seconds. {cur_cmdid=} {data=}"
                    )
                    data["result"] = "Error: Exceeded allotted wait time for result"
                    data["unconfirmed"] = True
                    data["error"] = data["result"]
                    self._note_sync_timeout()
                    return data
                else:
                    self.logger.warning(
                        f"SLOW message response.  {elapsed} seconds. {cur_cmdid=} {data=}"
                    )
                    # todo : dump out stats.  last run time on threads, connection status, etc.
            # Poll for response dict insertion. 0.01s (was 0.5s) is a 50x
            # improvement on minimum RPC latency — the response is populated
            # by the separate TCP reader thread the moment the firmware
            # replies, so the sleep here is only caller-side poll cadence.
            # Firmware round-trip is ~10-30 ms; at 10 ms poll we hit the
            # firmware floor with negligible CPU overhead (~100 polls/s).
            time.sleep(0.01)
        # Correlation point: the reply for cur_cmdid has just arrived, so
        # (now - start) is the firmware/wifi round-trip. Record it for the
        # rolling p50/p95 metering. Only successful replies land here; the
        # timeout path returns above without polluting the RTT samples.
        self._record_rtt(time.time() - start)
        self.logger.debug(f"response is {self.response_dict[cur_cmdid]}")
        self._note_sync_reply()
        reply = self.response_dict[cur_cmdid]
        if data.get("method") == "scope_speed_move" and motion_reply_ok(reply):
            from device.motion_authority import motion_kind

            if motion_kind(data) == "stop":
                self._motion.stopped(cur_cmdid)
        return reply

    def _record_rtt(self, latency_s: float) -> None:
        """Record one synchronous-RPC round-trip latency (seconds).

        Called on the caller thread the moment the firmware reply lands in
        ``response_dict``. Lock-free single deque append; the stats reader
        (:meth:`rpc_rtt_stats`) takes a defensive snapshot.
        """
        self._rtt_samples.append(latency_s)
        self.rtt_count_total += 1

    def rpc_rtt_stats(self):
        """Rolling p50/p95 (milliseconds) over the most recent RPC round-trips.

        Reads the sample deque lock-free (retrying on the rare
        ``deque mutated during iteration`` if a command completes mid-read).
        Percentiles use the nearest-rank method on a sorted copy.
        """
        samples = None
        for _ in range(5):
            try:
                samples = list(self._rtt_samples)
                break
            except RuntimeError:
                samples = None
        if not samples:
            return {
                "count": self.rtt_count_total,
                "sample_count": 0,
                "p50_ms": None,
                "p95_ms": None,
                "last_ms": None,
            }
        last_ms = round(samples[-1] * 1000.0, 1)
        ordered = sorted(samples)
        n = len(ordered)

        def pct(p):
            k = int(math.ceil(p / 100.0 * n)) - 1
            k = max(0, min(n - 1, k))
            return round(ordered[k] * 1000.0, 1)

        return {
            "count": self.rtt_count_total,
            "sample_count": n,
            "p50_ms": pct(50),
            "p95_ms": pct(95),
            "last_ms": last_ms,
        }

    def _update_eq_mode_from_device_state(self, response) -> bool:
        """Cache mount mode from a get_device_state reply.

        Confirms only when the reply actually carries a bool/int
        ``mount.equ_mode``; an absent, empty, partial or malformed mount block
        (e.g. ``null`` or the string ``"false"``, which is truthy) leaves the
        mode unconfirmed, so get_event_state never exposes it as real. Returns
        True if updated.
        """
        result = response.get("result") if isinstance(response, dict) else None
        mount = result.get("mount") if isinstance(result, dict) else None
        equ_mode = mount.get("equ_mode") if isinstance(mount, dict) else None
        if not isinstance(equ_mode, int):  # bool is an int subclass
            return False
        # Under the lock get_event_state reads these with, so a poller never
        # sees confirmed=True next to the previous mode.
        with self.event_state_lock:
            self.is_EQ_mode = bool(equ_mode)
            self.is_EQ_mode_confirmed = True
        return True

    # No-reply sync timeouts on a fresh connection before we log the auth-gap
    # diagnostic. This is 1, not several: a cold-start-busy scope and an
    # unauthenticated one look identical no matter how many timeouts you
    # count, and internal startup (guest_mode_init) only issues a single sync
    # call before it gives up on firmware_ver_int == 0 -- waiting for more
    # would mean this rarely fires without something else (a browser tab,
    # an Alpaca/ASCOM client) also polling the device.
    _AUTH_GAP_TIMEOUT_THRESHOLD = 1

    def _note_sync_reply(self) -> None:
        """Record that this connection got a sync reply; clears any auth-gap state."""
        self._consecutive_sync_timeouts = 0
        if not self._connection_had_sync_reply:
            self._connection_had_sync_reply = True
        if self._auth_gap_logged:
            self._auth_gap_logged = False
            self.logger.info(f"{self.device_name}: scope is answering commands again.")

    def _note_sync_timeout(self) -> None:
        """Track a sync-call timeout and, once this connection has strung
        together several with zero replies, log a clear diagnostic instead of
        timing out silently forever.  Gated on "never had a reply" so a scope
        that's merely busy mid-imaging (which already had working replies
        earlier in the connection) never trips this."""
        if self._connection_had_sync_reply:
            return
        self._consecutive_sync_timeouts += 1
        if (
            self._auth_gap_logged
            or self._consecutive_sync_timeouts < self._AUTH_GAP_TIMEOUT_THRESHOLD
        ):
            return
        self._auth_gap_logged = True
        if getattr(Config, "seestar_interop_pem", ""):
            self.logger.error(
                f"{self.device_name}: the scope has not answered a single command "
                "since connecting, even though interop_pem is configured. "
                "Authentication is likely failing (wrong key, or the firmware "
                "rejected verify_client) -- check the interop_pem path/contents, "
                "or authenticate via seestar-proxy and the Seestar app instead."
            )
        else:
            self.logger.error(
                f"{self.device_name}: the scope has not answered a single command "
                "since connecting -- it is only streaming events. Recent "
                "firmware requires authentication before it will reply to "
                "anything else. Set interop_pem in config.toml, or authenticate "
                "via seestar-proxy and the Seestar app, to restore control. (If "
                "the scope is genuinely just busy on a cold start, this clears "
                "on its own once it answers anything.)"
            )

    def get_event_state(self, params=None):
        with self.event_state_lock:
            if "scheduler" not in self.event_state:
                self.event_state["scheduler"] = {}
            self.event_state["scheduler"]["Event"] = "Scheduler"
            self.event_state["scheduler"]["state"] = self.schedule["state"]
            self.event_state["scheduler"]["is_stacking"] = self.schedule.get(
                "is_stacking", False
            )
            self.event_state["scheduler"]["is_stacking_paused"] = self.schedule.get(
                "is_stacking_paused", False
            )

            # Mount mode is not carried by any firmware event, but we cache it from
            # get_device_state (is_EQ_mode). Inject it here, like the scheduler
            # block, so pollers get it without a blocking RPC to the scope
            # (get_device_state times out during imaging). The block and its
            # equ_mode key are always present for existing pollers, but equ_mode
            # is None until actually read from the device (equ_mode_confirmed):
            # never expose the unconfirmed default as a real mode.
            if "mount" not in self.event_state:
                self.event_state["mount"] = {}
            self.event_state["mount"]["Event"] = "Mount"
            self.event_state["mount"]["equ_mode"] = (
                self.is_EQ_mode if self.is_EQ_mode_confirmed else None
            )
            self.event_state["mount"]["equ_mode_confirmed"] = self.is_EQ_mode_confirmed

            if "EqModePA" in self.event_state:
                self.event_state["3PPA"] = dict(self.event_state["EqModePA"])
                # The source dict still carries its own "Event": "EqModePA" field.
                # Classic UI's eventstatus.html matches cards via Jinja's
                # selectattr('Event', 'equalto', '3PPA'), which inspects this
                # embedded field rather than the event_state key -- so it must be
                # corrected to "3PPA" or the PolarAlign card never matches, even
                # after polar align genuinely completes.
                self.event_state["3PPA"]["Event"] = "3PPA"
            if "3PPA" in self.event_state:
                self.event_state["3PPA"]["eq_offset_alt"] = self.cur_pa_error_y
                self.event_state["3PPA"]["eq_offset_az"] = self.cur_pa_error_x
            if params is not None and "event_name" in params:
                event_name = params["event_name"]
                if event_name in self.event_state:
                    # Copy, not a reference -- callers (e.g. EventStatus.on_get)
                    # must not hold a live view into event_state once the lock
                    # is released.
                    result = dict(self.event_state[event_name])
                else:
                    result = {}
            else:
                # A snapshot copy, not the live dict: EventStatus.on_get iterates
                # this with .items() on the ALP request thread while
                # IncomingMsgThread concurrently inserts new top-level keys for
                # each previously-unseen firmware Event name -- iterating the
                # live dict raises "RuntimeError: dictionary changed size during
                # iteration" during an active goto's event burst (confirmed via
                # tests/system/test_flow.py::test_goto failing every run against
                # the emulator, event_state never reaching the caller as
                # anything but an empty/partial render).
                result = dict(self.event_state)
        return self.json_result("get_event_state", 0, result)

    # return if this device can control as master
    def is_client_master(self):
        client_master = True  # Assume master for older firmware
        if "Client" in self.event_state:
            client_master = self.event_state["Client"].get("is_master", True)
        return client_master

    def get_altaz_from_eq(self, in_ra, in_dec, obs_time, location=None):
        """(alt, az) in degrees for JNow (ra, dec) at ``obs_time``.

        ``location`` overrides the cached ``site_altaz_frame`` (used by the
        sun pre-flight when start-up has not run yet). With neither, returns
        the [9999.9, 9999.9] "frame not ready" sentinel.
        """
        if location is None:
            location = self.site_altaz_frame
        if location is None:
            self.logger.warning("SCC has a rouge thread trying to call BPA error!")
            return [9999.9, 9999.9]
        radec = Util.parse_coordinate(is_j2000=False, in_ra=in_ra, in_dec=in_dec)
        # Convert RA/Dec to Alt/Az
        altaz = radec.transform_to(AltAz(obstime=obs_time, location=location))
        self.logger.info(f"coord in az-alt: {altaz.az.deg}, {altaz.alt.deg}")
        return [altaz.alt.deg, altaz.az.deg]

    @staticmethod
    def _at_current_position(params) -> bool:
        """A mosaic item with RA and Dec -1 images where the scope already points."""
        ra, dec = params["ra"], params["dec"]
        return not isinstance(ra, str) and ra == -1 and dec == -1

    def is_hidden_by_horizon(self, target_name, coord) -> bool:
        """Whether the scheduler should skip ``target_name``, below the horizon now.

        Only with ``horizon_skip_hidden_targets`` set. The horizon is the
        configured profile, flat at 0 degrees without one, plus
        ``horizon_margin``.
        """
        if not Config.horizon_skip_hidden_targets:
            return False
        # An unusable file is logged once by the horizon module, not per item.
        profile, _error = horizon.configured_profile()
        try:
            result = horizon.visibility(coord, profile, Config.horizon_margin)
        except Exception as e:
            # Never let the check stop an unattended night: keep the target.
            self.logger.warning(f"Horizon check failed, {target_name} kept: {e}")
            return False
        if result is None:
            self.logger.warning(
                "Horizon check skipped: the site location is not set (lat / long are 0)."
            )
            return False
        if result["visible"]:
            return False
        self.logger.info(
            f"{target_name} is below the horizon: altitude {result['altitude']}, "
            f"azimuth {result['azimuth']}, horizon {result['horizon']} "
            f"+ margin {result['margin']} degrees. Moving to next schedule item if any."
        )
        return True

    def is_panel_hidden_by_horizon(self, panel_name, ra_hours, dec_deg) -> bool:
        """``is_hidden_by_horizon`` for a mosaic panel centred on JNow
        ``ra_hours``, ``dec_deg``; a panel whose position cannot be computed
        is kept."""
        if not Config.horizon_skip_hidden_targets:
            return False
        try:
            coord = Util.parse_coordinate(False, ra_hours, dec_deg)
        except Exception as e:
            self.logger.warning(f"Horizon check failed, {panel_name} kept: {e}")
            return False
        return self.is_hidden_by_horizon(panel_name, coord)

    def _publish_skipped_item(self, item_type, target_name):
        """Show a schedule item skipped behind the horizon in the scheduler
        state, until the next item starts."""
        item_state: SchedulerItemState = {
            "type": item_type,
            "schedule_item_id": self.schedule.get("current_item_id", "UNKNOWN"),
            "target_name": target_name,
            "action": "skipped: below the local horizon",
        }
        self.update_scheduler_state_obj(item_state)

    def get_pa_error(self, param):
        if self.cur_pa_error_x is None or self.cur_pa_error_y is None:
            return {"pa_error_alt": 9999.9, "pa_error_az": 9999.9}
        else:
            return {
                "pa_error_alt": self.cur_pa_error_y,
                "pa_error_az": self.cur_pa_error_x,
            }

    def set_setting(
        self,
        x_stack_l,
        x_continuous,
        d_pix,
        d_interval,
        d_enable,
        l_enhance,
        is_frame_calibrated,
        auto_af=False,
        stack_after_goto=False,
    ):
        # auto_af was introduced in recent firmware that seems to perform autofocus after a goto.
        result = self.send_message_param_sync(
            {"method": "set_setting", "params": {"auto_af": auto_af}}
        )
        self.logger.info(f"trying to set auto_af: {result}")

        # stack_after_goto is in 2.1+ firmware. Disable if possible
        result = self.send_message_param_sync(
            {"method": "set_setting", "params": {"stack_after_goto": stack_after_goto}}
        )
        self.logger.info(f"trying to set stack_after_goto: {result}")

        # TODO:
        #   heater_enable failed.
        #   lenhace should be by itself as it moves the wheel and thus need to wait a bit
        #    data = {"id":cmdid, "method":"set_setting", "params":{"exp_ms":{"stack_l":x_stack_l,"continuous":x_continuous}, "stack_dither":{"pix":d_pix,"interval":d_interval,"enable":d_enable}, "stack_lenhance":l_enhance, "heater_enable":heater_enable}}
        data: MessageParams = {
            "method": "set_setting",
            "params": {
                "exp_ms": {"stack_l": x_stack_l, "continuous": x_continuous},
                "stack_lenhance": l_enhance,
                "auto_3ppa_calib": True,
                "auto_power_off": False,
            },
        }

        result = self.send_message_param_sync(data)
        self.logger.info(f"result for set setting: {result}")

        result = self.send_message_param_sync(
            {
                "method": "set_setting",
                "params": {
                    "stack_dither": {
                        "pix": d_pix,
                        "interval": d_interval,
                        "enable": d_enable,
                    }
                },
            }
        )
        self.logger.info(f"result for set setting for dither: {result}")

        result = self.send_message_param_sync(
            {
                "method": "set_setting",
                "params": {"stack": {"dbe": False}, "frame_calib": is_frame_calibrated},
            }
        )
        self.logger.info(
            f"result for set setting for dbe and auto frame_calib: {result}"
        )

        response = self.send_message_param_sync({"method": "get_setting"})
        self.logger.info(f"get setting response: {response}")

        time.sleep(2)  # to wait for filter change
        return result

    def stop_goto_target(self):
        with self._admission_lock:
            if not self.is_goto():
                # A preflight may still be running before the local claim.
                self._motion.preempt()
                return "goto stopped already: no action taken"
        return self.stop_slew()

    def force_stop_goto(self):
        """Unconditional stop + force-clear of all goto state.

        Use when the user-facing goto is wedged — e.g. AutoGoto plate-
        solve has been retrying indefinitely (typical indoors / cloudy)
        and the AutoGoto event state is stuck on ``working``, so
        subsequent ``goto_target`` calls are rejected with "mount is in
        goto routine". Sends the firmware ``iscope_stop_view`` and
        force-clears every internal flag ``is_goto()`` /
        ``goto_target()`` consult, so the next goto is accepted
        immediately.

        Returns ``{"ok": <bool>, "stop_slew_result": <firmware reply>}``
        where ``ok`` is False if the firmware stop command could not be
        sent. Idempotent: safe to call when no goto is in flight.
        """
        # Use the standard stop_slew (iscope_stop_view stage:AutoGoto).
        # An earlier attempt to use iscope_stop_view WITHOUT stage as a
        # "stronger" reset turned out to side-trigger the firmware's
        # SecondView / Sleep mode, so the next iscope_start_view would
        # silently go to ContinuousExposure (live preview) instead of
        # firing AutoGoto. The narrower stage:AutoGoto stop avoids
        # that. The key value-add of force_stop_goto is therefore
        # NOT a different firmware command but the force-clearing of
        # local Python-side state below, so that is_goto() returns
        # False immediately and the next goto_target is accepted
        # without waiting for firmware events to flow back.
        command = self._goto
        result = None
        try:
            result = self.stop_slew()
        except Exception as exc:
            self.logger.warning("force_stop_goto: stop_slew raised %s", exc)
        with self._admission_lock:
            if command is not self._goto or (command and not motion_reply_ok(result)):
                return {"ok": motion_reply_ok(result), "stop_slew_result": result}
            self.mark_goto_status_as_stopped()
            self.mark_op_state("goto_target", "stopped")
        # Also clear the cached "PlateSolve fail" indicator so the
        # status panel doesn't keep showing stale red after the
        # operator has explicitly unwound the goto. The firmware
        # never resends a PlateSolve event in response to
        # iscope_stop_view; it only updates when a new plate-solve
        # runs. Same reasoning for the lingering Exposure-AutoGoto
        # tag that the eventstatus widget surfaces.
        for stale_key in ("PlateSolve", "Exposure", "ContinuousExposure"):
            try:
                if stale_key in self.event_state:
                    self.event_state[stale_key]["state"] = "stopped"
            except Exception as exc:
                self.logger.debug(
                    "force_stop_goto: clearing %s state raised %s", stale_key, exc
                )
        self.logger.info("force_stop_goto: cleared local goto state")
        return {"ok": motion_reply_ok(result), "stop_slew_result": result}

    def mark_goto_status_as_start(self):
        self.mark_op_state("AutoGoto", "start")

    def mark_goto_status_as_stopped(self):
        if self._goto and self._goto.event == "ScopeGoto":
            self.mark_op_state("ScopeGoto", "stopped")
        self.mark_op_state("AutoGoto", "stopped")

    def is_goto(self):
        with self.event_state_lock:
            return (
                self._goto_stops > 0
                or self.event_state.get("AutoGoto", {}).get("state")
                in ("working", "start")
                or (
                    self._goto is not None
                    and self._goto.event == "ScopeGoto"
                    and self.event_state.get("ScopeGoto", {}).get("state")
                    in ("working", "start")
                )
            )

    def is_goto_completed_ok(self):
        event = self._goto.event if self._goto else "AutoGoto"
        return self.event_state.get(event, {}).get("state") == "complete"

    def goto_target(self, params):
        # Capture motion ownership before parsing and preflight. A stop
        # during either may invalidate this request before its socket write.
        send = self._motion.bind(self._send_goto)
        try:
            parsed = Util.parse_coordinate(
                params["is_j2000"], params["ra"], params["dec"]
            )
            in_ra = float(parsed.ra.hour)
            in_dec = float(parsed.dec.deg)
            if not math.isfinite(in_ra) or not math.isfinite(in_dec):
                raise ValueError("Non-finite coordinates")
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            self.logger.warning("Invalid goto coordinates: %s", exc)
            return False
        if not self._radec_sun_safe(in_ra, in_dec, "goto_target"):
            return False

        data: MessageParams = {
            "method": "iscope_start_view",
            "params": {
                "mode": "star",
                "target_ra_dec": [in_ra, in_dec],
                "target_name": params.get("target_name", "unknown"),
                "lp_filter": False,
            },
        }
        if params.get("mosaic"):
            # Capture setup resets the frame when the goto carries none.
            data["params"]["mosaic"] = params["mosaic"]
        return send(data, "AutoGoto")

    def begin_motion(self, *, remote=False):
        with self._admission_lock:
            if self.is_goto() or self._scheduler_thread_alive():
                raise RuntimeError("Mount is busy")
            return self._motion.claim(remote=remote)

    def _send_goto(self, data, event):
        with self._admission_lock:
            if self.is_goto():
                self.logger.info("Failed to goto target: mount is in goto routine.")
                return False
            command = _GotoCommand(event)
            if not self._motion.owns_operation():
                try:
                    command.operation = self._motion.claim()
                except RuntimeError:
                    self.logger.warning("Goto refused: mount busy or preempted")
                    return False
            with self.event_state_lock:
                self._goto = command
                self.event_state[event] = {"Event": event, "state": "start"}
            self._goto_waiter.command = command

        try:
            if command.operation:
                with self._motion.operation(command.operation):
                    reply = self.send_message_param_sync(data)
            else:
                reply = self.send_message_param_sync(data)
        except Exception as exc:
            self.logger.warning("No goto acknowledgement: %s", exc)
            reply = None

        if motion_reply_ok(reply):
            return not command.cancelled and command.terminal in (None, "complete")
        if (
            isinstance(reply, dict)
            and not reply.get("unconfirmed")
            and (reply.get("error") is not None or reply.get("code", 0) != 0)
        ):
            with self._admission_lock:
                if self._goto is command and command.terminal is None:
                    self.mark_op_state(event, "fail")
        else:
            # Silence/timeout is ambiguous. Do not admit another slew until
            # the scope has acknowledged a stop or sent a terminal event.
            self._reconcile_goto(command)
        return False

    def _reconcile_goto(self, command):
        try:
            self.stop_slew(_expected=command)
        except Exception as exc:
            self.logger.warning("No goto stop acknowledgement: %s", exc)

    def _radec_sun_safe(self, in_ra, in_dec, label="scope_goto") -> bool:
        """Validate a sky target at this scope's site before claiming a goto."""
        from device import sun_safety as ss

        if ss.sun_safety_is_locked_out(self.device_num):
            return False
        if not Config.sun_avoidance_enabled:
            return True
        try:
            from astropy.time import Time as _AstropyTime

            site = ss.scope_site(self.device_num, self.site_altaz_frame)
            if ss._location_is_unset(site.lat_deg, site.lon_deg):
                self.logger.warning(
                    "%s refused: observer location is not set or invalid", label
                )
                return False
            kwargs = {}
            if self.site_altaz_frame is None:
                kwargs["location"] = EarthLocation(
                    lat=site.lat_deg * u.deg, lon=site.lon_deg * u.deg, height=10 * u.m
                )
            alt, az = map(
                float,
                self.get_altaz_from_eq(in_ra, in_dec, _AstropyTime.now(), **kwargs),
            )
            if not -90 <= alt <= 90 or not math.isfinite(az):
                return False
            safe, reason = ss.is_sun_safe(az % 360, alt, **ss.sun_options(site))
        except Exception as exc:
            self.logger.warning(
                "%s refused: sun-safety pre-flight failed: %s", label, exc
            )
            return False
        if not safe:
            self.logger.warning("%s refused: %s", label, reason)
        return safe

    # {"method":"scope_goto","params":{"ra":1.2345,"dec":75.0}}
    def start_scope_goto(self, params):
        in_ra = params[0]
        in_dec = params[1]
        self.logger.info(f"slew to {in_ra}, {in_dec}")

        # Pre-flight sun-avoidance check (see _radec_sun_safe).
        send = self._motion.bind(self._send_goto)
        if not self._radec_sun_safe(in_ra, in_dec, "scope_goto"):
            return False

        data: MessageParams = {
            "method": "scope_goto",
            "params": {"ra": in_ra, "dec": in_dec},
        }
        # A raw scope_goto emits ScopeGoto, without an AutoGoto plate solve.
        return send(data, "ScopeGoto")

    def _slew_to_ra_dec(self, params, *, timeout_s=600):
        if not self.start_scope_goto(params):
            return False
        if timeout_s == 600:
            return self.wait_end_op("goto_target")
        return self.wait_end_op("goto_target", timeout_s=timeout_s)

    def sync_target(self, params):
        if self.schedule["state"] != "stopped" and self.schedule["state"] != "complete":
            msg = f"Cannot sync target while scheduler is active: {self.schedule['state']}"
            self.logger.warning(msg)
            return msg
        else:
            return self._sync_target(params)

    def _sync_target(self, params):
        in_ra = params[0]
        in_dec = params[1]
        self.logger.info("%s: sync to target... %s %s", self.device_name, in_ra, in_dec)
        data: MessageParams = {
            "method": "scope_sync",
            "params": {"ra": in_ra, "dec": in_dec},
        }
        result = self.send_message_param_sync(data)
        if "error" in result:
            self.logger.info(f"Failed to sync: {result}")
        else:
            sleep(2)
        return result

    def stop_slew(self, *, _expected=None):
        """Stop the current motion, or reconcile only a specific timed-out goto."""
        with self._admission_lock:
            command = self._goto
            if _expected is None:
                self._motion.preempt()
            elif command is not _expected or command.terminal or self._goto_stops:
                return None
            if command and not command.terminal:
                command.cancelled = True
                if command.event == "ScopeGoto":
                    self._motion.require_idle(True)
            # A terminal event can arrive during this RPC. Keep admission
            # closed until the stop can no longer affect a newer command.
            self._goto_stops += 1
        try:
            result = self.send_message_param_sync(
                {"method": "iscope_stop_view", "params": {"stage": "AutoGoto"}}
            )
            confirmed = motion_reply_ok(result)
            if command and command.event == "ScopeGoto" and command.cancelled:
                # A view-stop acknowledgement alone cannot establish that a
                # raw mount slew ended. Check the firmware's mount state.
                state = self.send_message_param_sync({"method": "get_device_state"})
                info = state.get("result") if isinstance(state, dict) else None
                mount = info.get("mount") if isinstance(info, dict) else None
                confirmed = isinstance(mount, dict) and mount.get("move_type") == "none"
                if confirmed:
                    self._motion.require_idle(False)
                    if not motion_reply_ok(result):
                        result = {"result": 0, "reconciled": True}
            with self._admission_lock:
                if confirmed and (command is None or not command.terminal):
                    self.mark_goto_status_as_stopped()
                elif not confirmed:
                    self.logger.warning(
                        "Unconfirmed stop. Verify mount idle before retrying."
                    )
                    return {"error": "Mount stop unconfirmed", "unconfirmed": True}
            return result
        finally:
            with self._admission_lock:
                self._goto_stops -= 1

    def _move_scope_sun_safe(self, angle=None, speed=None, dur=None) -> bool:
        """Check the complete manual jog in calibrated sky coordinates."""
        from device import sun_safety as ss
        from device.live_tracker import load_session_mount_frame

        from device.plant_limits import AzimuthLimits, CumulativeAzTracker

        try:
            # Standalone drivers may have no mount inventory. The service
            # always requires the active device's own verified limits.
            managed = self._motion.require_monitor
            if not managed and not Config.sun_avoidance_enabled:
                return True
            read = ss.make_scope_altaz_reader(
                lambda method: self.send_message_param_sync({"method": method})
            )
            before_read = time.monotonic()
            point = read()
            if point is None:
                return False
            az, el = point
            limits = None
            if managed:
                limits = AzimuthLimits.for_telescope(self.device_num)
                if limits is None:
                    raise ValueError("Missing travel limits")
                tracker = CumulativeAzTracker.for_telescope(
                    self.device_num, az, limits=limits
                )
                limits = tracker.effective_limits(limits)
                az = tracker.cum_az_deg
            options = frame = None
            if Config.sun_avoidance_enabled:
                site = ss.scope_site(self.device_num, self.site_altaz_frame)
                if ss._location_is_unset(site.lat_deg, site.lon_deg):
                    return False
                sun_az, sun_alt = ss.compute_sun_altaz(
                    lat_deg=site.lat_deg, lon_deg=site.lon_deg
                )
                if not math.isfinite(sun_az) or not -90 <= sun_alt <= 90:
                    return False
                # Include twilight that may start before the jog expires.
                if sun_alt >= Config.sun_avoidance_alt_threshold_deg - 0.1:
                    frame = load_session_mount_frame(self.device_num, required=True)
                    if frame is None:
                        return False
                    options = ss.sun_options(site)
            if angle is None or speed is None:
                return (
                    options is None
                    or ss.is_sun_safe(*ss.rotate_pointing(frame, *point), **options)[0]
                )
            reason, message = ss.check_command_path(
                az,
                el,
                angle,
                speed,
                3 if dur is None else dur,
                frame=frame,
                options=options,
                limits=limits,
                encoder_az=point[0],
                age_s=time.monotonic() - before_read,
                previous_rate=self._motion.jog_rate(),
            )
            if reason:
                self.logger.warning("move_scope refused: %s", message)
            return reason is None
        except Exception as exc:
            self.logger.warning(
                "move_scope refused: jog path sun check failed: %s", exc
            )
            return False

    # {"method":"scope_speed_move","params":{"speed":1440,"angle":270,"dur_sec":10}}
    # angle: direction in degrees; speed: native units, firmware clamps at 1440.
    def move_scope(self, in_angle: int, in_speed: int, in_dur=3):
        self.logger.debug(
            "%s: moving slew angle: %s, speed: %s, dur: %s",
            self.device_name,
            in_angle,
            in_speed,
            in_dur,
        )
        if in_speed != 0 and not (
            0 < in_speed <= 1440 and 0 <= in_angle <= 360 and 0 < in_dur <= 10
        ):
            return False
        send = self._motion.bind(self.send_message_param_sync)
        if in_speed != 0 and self.is_goto():
            self.logger.warning("Failed to move scope: mount is in goto routine.")
            return False

        # Sun-safety: refuse manual jogs while the SunSafetyMonitor holds the
        # emergency lockout (it owns the mount during an active jog-away), and
        # refuse when the current pointing, or the forward-simulated jog path,
        # is inside the sun-avoidance cone.
        # The goto path (`_slew_to_ra_dec`) and the velocity_controller
        # speed_move wrapper apply the same guard. A stop (speed 0) normally
        # must always pass: refusing it would keep the motor running on the
        # last command — the opposite of what the guard protects against
        # (ASCOM MoveAxis(rate=0) is the standard stop gesture). The one
        # exception is while the emergency jog-away is executing: a stop then
        # would truncate the jog (see the in_speed == 0 branch below).
        if in_speed != 0:
            from device.sun_safety import sun_safety_is_locked_out

            if sun_safety_is_locked_out(self.device_num):
                self.logger.warning(
                    "Failed to move scope: sun-safety emergency lockout active."
                )
                return False
            if not self._move_scope_sun_safe(in_angle, in_speed, in_dur):
                return False
        else:
            # in_speed == 0 is a stop. While the SunSafetyMonitor's emergency
            # jog-away is executing, a stop would truncate the jog and
            # re-strand the mount inside the sun cone — and periodic ASCOM
            # MoveAxis(rate=0) heartbeats would truncate every re-jog,
            # producing an unbounded trip loop. The jog's own firmware dur_sec
            # bounds the motion, so treat the stop as a no-op while a jog is in
            # progress.
            from device.sun_safety import sun_safety_jog_in_progress

            if sun_safety_jog_in_progress(self.device_num):
                self.logger.warning(
                    "move_scope stop suppressed: sun-safety jog in progress."
                )
                return True

        data: MessageParams = {
            "method": "scope_speed_move",
            "params": {"speed": in_speed, "angle": in_angle, "dur_sec": in_dur},
        }
        if in_speed == 0:
            self._motion.preempt()
        return motion_reply_ok(send(data))

    def _start_auto_focus(self):
        self.logger.info("start auto focus...")
        result = self.send_message_param_sync({"method": "start_auto_focuse"})
        if "error" in result:
            self.logger.error("Faild to start auto focus: %s", result)
            return False
        return True

    def try_auto_focus(self, try_count: int) -> bool:
        self.logger.info("trying auto_focus...")
        focus_count = 0
        result = False
        while focus_count < try_count:
            focus_count += 1
            self.logger.info(
                "%s: focusing try %s of %s...",
                self.device_name,
                str(focus_count),
                str(try_count),
            )
            if focus_count > 1:
                time.sleep(5)
            # Reset state to "working" before each attempt so that wait_end_op
            # doesn't immediately return the stale result from the previous try.
            self.mark_op_state("AutoFocus", "working")
            if self._start_auto_focus():
                result = self.wait_end_op("AutoFocus")
                if result:
                    break
        # give extra time to settle focuser
        time.sleep(2)
        self.logger.info(f"auto_focus completed with result {result}")
        if result:
            self.event_state["AutoFocus"]["state"] = "complete"
        else:
            self.event_state["AutoFocus"]["state"] = "fail"
        return result

    def _try_dark_frame(self):
        self.logger.info("start dark frame measurement...")
        self.mark_op_state("DarkLibrary", "working")
        result = self.send_message_param_sync({"method": "iscope_stop_view"})

        # seem like there's a side effect here of autofocus state was set to "cancel" after stop view
        time.sleep(1)
        if "AutoFocus" in self.event_state:
            self.event_state["AutoFocus"]["state"] = "complete"

        result = self.send_message_param_sync({"method": "start_create_dark"})
        if "error" in result:
            self.logger.error("Faild to start create darks: %s", result)
            return False
        response = self.send_message_param_sync(
            {"method": "set_control_value", "params": ["gain", Config.init_gain]}
        )
        self.logger.info(f"dark frame measurement setting gain response: {response}")
        result = self.wait_end_op("DarkLibrary")

        if result:
            response = self.send_message_param_sync(
                {"method": "iscope_stop_view", "params": {"stage": "Stack"}}
            )
            self.logger.info(
                f"Response from stop stack after dark frame measurement: {response}"
            )
            time.sleep(1)
        else:
            self.logger.warning("Create dark frame data failed.")
        return result

    def _read_stack_state(self):
        """Fresh firmware state after a missing reply. Never use cached View."""
        reply = self.send_message_param_sync({"method": "get_view_state"})
        result = reply.get("result") if isinstance(reply, dict) else None
        view = result.get("View") if isinstance(result, dict) else None
        if not isinstance(view, dict):
            return None
        state = view.get("state")
        if state in ("idle", "complete", "stopped", "cancel", "fail"):
            return False
        if state == "working" and view.get("stage"):
            return view["stage"] == "Stack"
        return None

    def stop_stack(self):
        self.logger.info("%s: stop stacking...", self.device_name)
        self._stack_uncertain = True
        result = self.send_message_param_sync(
            {"method": "iscope_stop_view", "params": {"stage": "Stack"}}
        )
        if not motion_reply_ok(result):
            if self._read_stack_state() is not False:
                return {"error": "Stack stop unconfirmed", "unconfirmed": True}
            result = {"result": 0, "reconciled": True}
        self.schedule["is_stacking"] = False
        self._stack_uncertain = False
        return result

    def play_sound(self, in_sound_id: int):
        self.logger.info("%s: playing sound...", self.device_name)
        req: MessageParams = {"method": "play_sound", "params": {"num": in_sound_id}}
        result = self.send_message_param_sync(req)
        time.sleep(1)
        return result

    def apply_rotation(self, matrix, degrees):
        # Convert degrees to radians
        radians = math.radians(degrees)

        # Define the rotation matrix
        rotation_matrix = np.array(
            [
                [math.cos(radians), -math.sin(radians)],
                [math.sin(radians), math.cos(radians)],
            ]
        )

        # Multiply the original matrix by the rotation matrix
        rotated_matrix = np.dot(rotation_matrix, matrix)

        return rotated_matrix

    def adjust_mag_declination(self, params):
        adjust_mag_dec = params.get("adjust_mag_dec", False)
        fudge_angle = params.get("fudge_angle", 0.0)
        self.logger.info(
            f"adjusting device's compass bearing to account for the magnetic declination at device's position. Adjust:{adjust_mag_dec}, Fudge Angle: {fudge_angle}"
        )
        response = self.send_message_param_sync(
            {"method": "get_device_state", "params": {"keys": ["location_lon_lat"]}}
        )
        result = response["result"]
        loc = result["location_lon_lat"]

        response = self.send_message_param_sync({"method": "get_sensor_calibration"})
        compass_data = response["result"]["compassSensor"]
        x11 = compass_data["x11"]
        y11 = compass_data["y11"]
        x12 = compass_data["x12"]
        y12 = compass_data["y12"]

        total_angle = fudge_angle
        if adjust_mag_dec:
            mag_dec = geomag.declination(loc[1], loc[0])
            self.logger.info(
                f"mag declination for {loc[1]}, {loc[0]} is {mag_dec} degrees"
            )
            total_angle += mag_dec

        # Convert the 2x2 matrix into a set of points (pairs of coordinates)
        # We treat each column of the matrix as a point (x, y)
        in_matrix = np.array(
            [
                [x11, x12],  # First column: (x1, y1)
                [y11, y12],
            ]
        )  # Second column: (x2, y2)

        out_matrix = self.apply_rotation(in_matrix, total_angle)

        # Convert the rotated points back into matrix form
        x11 = out_matrix[0, 0]
        y11 = out_matrix[1, 0]
        x12 = out_matrix[0, 1]
        y12 = out_matrix[1, 1]

        params = {
            "compassSensor": {
                "x": compass_data["x"],
                "y": compass_data["y"],
                "z": compass_data["z"],
                "x11": x11,
                "x12": x12,
                "y11": y11,
                "y12": y12,
            }
        }
        self.logger.info("sending adjusted compass sensor data:", params)
        response = self.send_message_param_sync(
            {"method": "set_sensor_calibration", "params": params}
        )
        result_text = (
            f"Adjusted compass calibration to offset by total of {total_angle} degrees."
        )
        self.logger.info(result_text)
        response["result"] = result_text
        return response

    def start_stack(self, params=None):
        if params is None:
            params = {"gain": Config.init_gain, "restart": True}
        stack_type = params.get("stack_type")
        if stack_type:
            self.logger.info("Setting stack type: %s", stack_type)
            self.send_message_param_sync(
                {"method": "set_stack_type", "params": {"type": stack_type}}
            )
        for attempt in range(2):
            self._stack_uncertain = True
            result = self.send_message_param_sync(
                {
                    "method": "iscope_start_stack",
                    "params": {"restart": params["restart"]},
                }
            )
            if motion_reply_ok(result):
                break
            # Retry explicit refusals only. A lost reply might be a successful
            # restart, and blindly repeating it discards the current exposure.
            rejected = (
                isinstance(result, dict)
                and not result.get("unconfirmed")
                and (result.get("error") is not None or result.get("code", 0) != 0)
            )
            if not rejected:
                active = self._read_stack_state()
                if active is True:
                    break
                if active is None:
                    self.stop_stack()
                else:
                    self._stack_uncertain = False
                return False
            self._stack_uncertain = False
            if attempt:
                self.logger.error("Failed to start stack: %s", result)
                return False
            time.sleep(2)
        self._stack_uncertain = False
        self.schedule["is_stacking"] = True
        if "gain" in params:
            stack_gain = params["gain"]
            result = self.send_message_param_sync(
                {"method": "set_control_value", "params": ["gain", stack_gain]}
            )
            self.logger.info(result)
        return "error" not in result

    def get_last_image(self, params):
        album_result = self.send_message_param_sync({"method": "get_albums"})
        album_result = album_result["result"]
        parent_folder = album_result["path"]
        first_list = album_result["list"][0]
        is_subframe = params["is_subframe"]
        result_url = ""
        result_name = None
        self.logger.info("first_list: %s", first_list)
        for files in first_list["files"]:
            if (is_subframe and files["name"].endswith("-sub")) or (
                not is_subframe and not files["name"].endswith("-sub")
            ):
                result_url = files["thn"]
                result_name = files["name"]
                break
        if not params["is_thumb"]:
            result_url = result_url.partition("_thn.jpg")[0] + ".jpg"
        return {
            "url": "http://" + self.host + "/" + parent_folder + "/" + result_url,
            "name": result_name,
        }

    def stop_plate_solve_loop(self):
        self.logger.info("stop plate solve loop...")
        self.send_message_param_sync({"method": "stop_polar_align"})
        return True

    # move to a good starting point position specified by lat and lon
    # scheduler state example: {"state":"working", "schedule_id":"abcdefg",
    #       "result":0, "error":"dummy error",
    #       "cur_schedule_item":{   "type":"mosaic", "schedule_item_GUID":"abcde", "state":"working",
    #                               "stack_status":{"target_name":"test_target", "stack_count": 23, "rejected_count": 2},
    #                               "item_elapsed_time_s":123, "item_remaining_time":-1}
    #       }

    def start_up_thread_fn(self, params, is_from_schedule=False):
        with self._admission_lock:
            if self._scheduler_cancelled.is_set():
                return
            self.schedule["state"] = "working"
        try:
            self.logger.info("start up sequence begins ...")
            self.play_sound(80)
            self.schedule["item_number"] = (
                0  # there is really just one item in this container schedule, with many sub steps
            )
            item_state: SchedulerItemState = {
                "type": "start_up_sequence",
                "schedule_item_id": "Not Applicable",
                "action": "set configurations",
            }
            self.update_scheduler_state_obj(item_state)
            tz_name = tzlocal.get_localzone_name()
            tz = tzlocal.get_localzone()
            now = datetime.now(tz)
            date_json = {
                "year": now.year,
                "mon": now.month,
                "day": now.day,
                "hour": now.hour,
                "min": now.minute,
                "sec": now.second,
                "time_zone": tz_name,
            }
            date_data: MessageParams = {"method": "pi_set_time", "params": date_json}

            do_AF = params.get("auto_focus", False)
            do_3PPA = params.get("3ppa", False)
            do_dark_frames = params.get("dark_frames", False)
            dec_pos_index = params.get("dec_pos_index", Config.dec_pos_index)

            self.logger.info(
                f"begin start_up sequence with seestar_alp version {Version.app_version()}"
            )

            from device.scope_state import scope_config

            cfg = scope_config(self.device_num)
            lat = cfg.get("init_lat", Config.init_lat)
            lon = cfg.get("init_long", Config.init_long)
            if "lat" in params and "lon" in params:
                lat, lon = params["lat"], params["lon"]
            if lat == 0 and lon == 0:
                coordinates = Util.get_current_gps_coordinates()
                if coordinates is not None:
                    lat, lon = coordinates
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("Invalid startup coordinates")
            # This instance owns its startup site. Other devices can be at
            # different locations even when sharing the same Alpaca server.
            self.site_latitude, self.site_longitude = lat, lon
            self.site_altaz_frame = EarthLocation(
                lat=lat * u.deg,
                lon=lon * u.deg,
                height=float(cfg.get("init_alt", 10)) * u.m,
            )
            loc_param = {"lat": lat, "lon": lon, "force": True}
            loc_data: MessageParams = {
                "method": "set_user_location",
                "params": loc_param,
            }
            lang_data: MessageParams = {
                "method": "set_setting",
                "params": {"lang": "en"},
            }

            self.logger.info("verify datetime string: %s", date_data)
            self.logger.info("verify location string: %s", loc_data)

            response = self.send_message_param_sync({"method": "pi_is_verified"})
            self.logger.info(f"pi_is_verified response: {response}")

            msg = f"Setting location to {lat}, {lon}"
            self.logger.info(msg)
            self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg

            time_result = self.send_message_param_sync(date_data)
            if "error" in time_result:
                self.logger.warning(f"Failed to set scope time: {time_result}")
            else:
                self.logger.info(f"Set scope time: {time_result}")
            response = self.send_message_param_sync(loc_data)
            if "error" in response:
                self.logger.error(f"Failed to set location: {response}")
            else:
                self.logger.info(f"response from set location: {response}")
            self.send_message_param_sync(lang_data)

            is_dew_on = Config.init_dew_heater_power > 0
            self.send_message_param_sync(
                {
                    "method": "pi_output_set2",
                    "params": {
                        "heater": {
                            "state": is_dew_on,
                            "value": Config.init_dew_heater_power,
                        }
                    },
                }
            )

            # save frames setting: set_setting {"stack": ...} is the documented
            # path; set_stack_setting is kept as a fallback for older firmware.
            save_frames = {
                "save_discrete_ok_frame": Config.init_save_good_frames,
                "save_discrete_frame": Config.init_save_all_frames,
            }
            response = self.send_message_param_sync(
                {"method": "set_setting", "params": {"stack": save_frames}}
            )
            if not isinstance(response, dict) or "error" in response:
                self.send_message_param_sync(
                    {"method": "set_stack_setting", "params": save_frames}
                )

            # Put this here for people not running PA
            self.set_setting(
                Config.init_expo_stack_ms,
                Config.init_expo_preview_ms,
                Config.init_dither_length_pixel,
                Config.init_dither_frequency,
                Config.init_dither_enabled,
                Config.init_activate_LP_filter,
                Config.is_frame_calibrated,
            )

            response = self.send_message_param_sync({"method": "get_device_state"})
            # make sure we have the right firmware version here
            self.firmware_ver_int = response["result"]["device"]["firmware_ver_int"]
            self.logger.info(f"Firmware version: {self.firmware_ver_int}")

            # EQ mode from actual device state; config value may not reflect the
            # mount. The receive thread already cached it from this reply.
            if self.is_EQ_mode_confirmed:
                self.logger.info(f"EQ mode from device state: {self.is_EQ_mode}")

            if do_3PPA and not self.is_EQ_mode:
                self.logger.warning("Cannot do 3PPA without EQ mode. Will skip 3PPA.")
                do_3PPA = False

            if self.firmware_ver_int < 2427:
                msg = "Your firmware version is too old. Please update to at least 4.27 or use the older version of the app (e.g., 2.5.x)"
                self.logger.error(msg)
                self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
                self.schedule["state"] = "stopping"
                return

            result = True

            if do_3PPA:
                msg = "perform PA Alignment"
                self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
                self.logger.info(msg)
                time.sleep(1.0)
                response = self.send_message_param_sync(
                    {
                        "method": "start_polar_align",
                        "params": {"restart": True, "dec_pos_index": dec_pos_index},
                    }
                )

                self.mark_op_state("EqModePA", "working")
                result = self.wait_end_op("EqModePA")
                self.mark_op_state("EqModePA", "complete")
                # Take us out of view mode. Can prevent successive polar alignments.
                self.send_message_param_sync({"method": "iscope_stop_view"})
                if not result:
                    msg = "Failed to perform polar alignment."
                    self.logger.warning(msg)
                    self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg

            if self.schedule["state"] != "working":
                return

            # This needs to be after polar align.  Some values are reset by the polar align routine.
            self.set_setting(
                Config.init_expo_stack_ms,
                Config.init_expo_preview_ms,
                Config.init_dither_length_pixel,
                Config.init_dither_frequency,
                Config.init_dither_enabled,
                Config.init_activate_LP_filter,
                Config.is_frame_calibrated,
            )

            if do_AF:
                if not do_3PPA:
                    self.logger.warning(
                        "Seestar starts in a parked position. Performing Auto Focus without Polar Alignment will result in a failed Auto Focus. Skipping."
                    )

                else:
                    # need to make sure we are in star mode
                    result = self.send_message_param_sync(
                        {"method": "iscope_start_view", "params": {"mode": "star"}}
                    )
                    self.logger.info(f"start star mode: {result}")
                    time.sleep(2)
                    msg = "auto focus"
                    self.logger.info(msg)
                    self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
                    result = self.try_auto_focus(2)
                    if not result:
                        msg = "Auto focus was unsuccessful."
                        self.logger.warning(msg)
                        self.schedule["state"] = "stopping"
                        self.event_state["scheduler"]["cur_scheduler_item"][
                            "action"
                        ] = msg
                        return

            if self.schedule["state"] != "working":
                return

            if do_dark_frames:
                msg = "dark frame measurement"
                self.logger.info(msg)
                self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
                result = self._try_dark_frame()
                if not result:
                    msg = "Failed to take dark frame data."
                    self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
                    self.logger.warning(msg)
                    self.schedule["state"] = "stopping"
                    return
                else:
                    time.sleep(1)

            if self.schedule["state"] != "working":
                return

            self.logger.info(f"Start-up sequence result: {result}")
            self.event_state["scheduler"]["cur_scheduler_item"]["action"] = "complete"

        finally:
            time.sleep(1)
            if (
                "View" not in self.event_state
                or "mode" not in self.event_state["View"]
                or self.event_state["View"]["mode"] != "star"
            ):
                self.send_message_param_sync(
                    {"method": "iscope_start_view", "params": {"mode": "star"}}
                )
                time.sleep(2)
            if self.schedule["state"] == "stopping":
                self.schedule["state"] = "stopped"
                self.play_sound(82)
            elif not is_from_schedule and not self._scheduler_cancelled.is_set():
                self.schedule["state"] = "complete"
                self.play_sound(82)

    def _item_cancelled(self):
        return (
            self.schedule["state"] != "working"
            or self.schedule["is_skip_requested"]
            or self._scheduler_cancelled.is_set()
        )

    def pause_scheduler(self, params):
        with self._admission_lock:
            exposure = self._exposure
            if (
                self._item_cancelled()
                or not self.schedule["is_stacking"]
                or self.schedule["is_stacking_paused"]
                or (
                    exposure
                    and (exposure.closing or not exposure.transition_done.is_set())
                )
            ):
                return self.json_result(
                    "pause_scheduler", -1, "Scheduler is not stacking."
                )
            if exposure:
                exposure.transition_done.clear()
        try:
            result = self.stop_stack()
            if motion_reply_ok(result):
                with self._admission_lock:
                    if exposure:
                        exposure.pause()
                    self.schedule["is_stacking_paused"] = True
            return result
        finally:
            if exposure:
                exposure.transition_done.set()

    def continue_scheduler(self, params):
        with self._admission_lock:
            exposure = self._exposure
            if (
                self._item_cancelled()
                or self.schedule["is_stacking"]
                or not self.schedule["is_stacking_paused"]
                or (
                    exposure
                    and (exposure.closing or not exposure.transition_done.is_set())
                )
            ):
                return self.json_result(
                    "continue_scheduler", -1, "Scheduler is not paused."
                )
            if exposure:
                exposure.transition_done.clear()
        try:
            if not self.start_stack({"restart": False}):
                return self.json_result(
                    "continue_scheduler", -1, "Failed to continue stacking."
                )
            with self._admission_lock:
                if exposure:
                    exposure.resume()
                self.schedule.update(is_stacking_paused=False, is_stacking=True)
            return self.json_result("continue_scheduler", 0, "")
        finally:
            if exposure:
                exposure.transition_done.set()

    def skip_scheduler_cur_item(self, params):
        with self._admission_lock:
            if self._item_cancelled():
                return self.json_result(
                    "skip_scheduler_cur_item", -1, "No active item or already skipping."
                )
            # The capture worker owns the stack. Do not discard its cleanup
            # obligation by clearing is_stacking here.
            self.schedule["is_skip_requested"] = True
        return self.json_result(
            "skip_scheduler_cur_item", 0, "Requested to skip current item."
        )

    def _capture_panel(self, params, seconds, item_remaining):
        """Own one stack from startup through cleanup, including stop/skip."""
        exposure = Exposure(seconds)
        item = self.event_state["scheduler"]["cur_scheduler_item"]
        with self._admission_lock:
            if self._item_cancelled() or self._exposure is not None:
                return False
            self._exposure = exposure
            # Pausing is allowed only once stack setup (including gain) ends.
            exposure.transition_done.clear()
        started = False
        try:
            if not self.start_stack(params):
                item["action"] = "Failed to start stacking."
                self.logger.warning(item["action"])
                return False
            with self._admission_lock:
                self.schedule["is_stacking"] = True
                exposure.resume()
                exposure.transition_done.set()
                started = True
            while True:
                with self._admission_lock:
                    if self._item_cancelled():
                        return False
                    remaining = exposure.remaining()
                    item["panel_remaining_time_s"] = math.ceil(remaining)
                    item["item_remaining_time_s"] = math.ceil(
                        max(0, item_remaining - seconds + remaining)
                    )
                    if remaining <= 0:
                        break
                threading.current_thread().last_run = datetime.now()
                time.sleep(min(1.0, remaining))
        finally:
            with self._admission_lock:
                exposure.closing = True
            # A concurrent resume can finish after a skip. Wait until its
            # outcome is known before deciding whether a stop is necessary.
            if started:
                exposure.transition_done.wait()
            try:
                if self.schedule["is_stacking"] or self._stack_uncertain:
                    self.stop_stack()
            finally:
                with self._admission_lock:
                    if self._stack_uncertain:
                        self._scheduler_cancelled.set()
                        self.schedule["state"] = "stopped"
                        item["action"] = "Stack stop unconfirmed. Check the device."
                    self.schedule["is_stacking_paused"] = False
                    self._exposure = None
        return not self._stack_uncertain

    def action_set_dew_heater(self, params):
        response = self.send_message_param_sync(
            {
                "method": "pi_output_set2",
                "params": {
                    "heater": {"state": params["heater"] > 0, "value": params["heater"]}
                },
            }
        )
        return response

    def action_set_exposure(self, params):
        set_response = self.send_message_param_sync(
            {"method": "set_setting", "params": {"exp_ms": {"stack_l": params["exp"]}}}
        )
        dark_response = self.send_message_param_sync({"method": "start_create_dark"})
        response = {
            "set_response": set_response,
            "dark_response": dark_response,
        }
        return response

    def action_start_up_sequence(self, params):
        if self.schedule["state"] != "stopped" and self.schedule["state"] != "complete":
            return self.json_result(
                "start_up_sequence", -1, "Device is busy. Try later."
            )
        response = self.send_message_param_sync(
            {"method": "set_setting", "params": {"master_cli": True}}
        )
        self.logger.info(f"set master_cli response: {response}")
        if not self.is_client_master():
            self.json_result(
                "start_up_sequence",
                -1,
                "Alp is not the device controller. Will try to grab control first.",
            )
            return self.json_result(
                "Need to be master client to start up sequence.",
                -1,
                "Need to be master client to start up sequence.",
            )

        with self._admission_lock:
            if (
                self.schedule["state"] not in ("stopped", "complete")
                or self._scheduler_thread_alive()
            ):
                return self.json_result(
                    "start_up_sequence", -1, "Device is busy. Try later."
                )
            response = self._launch_scheduler(
                self.schedule.copy(), 0, lambda: self.start_up_thread_fn(params, False)
            )
            if response is not self.schedule:
                return response
        return self.json_result("start_up_sequence", 0, "Sequence started.")

    # {"method":"set_sequence_setting","params":[{"group_name":"Kai_goto_target_name"}]}
    def set_target_name(self, name):
        req: MessageParams = {
            "method": "set_sequence_setting",
            "params": [{"group_name": name}],
        }
        return self.send_message_param_sync(req)

    # scheduler state example: {"state":"working", "schedule_id":"abcdefg",
    #       "result":0, "error":"dummy error",
    #       "cur_schedule_item":{   "type":"mosaic", "schedule_item_GUID":"abcde",
    #                               "stack_status":{"target_name":"test_target", "action":"blah blah", "stack_count": 23, "rejected_count": 2},
    #                               "item_elapsed_time_s":123, "item_remaining_time_s":-1}
    #       }

    def spectra_thread_fn(self, params):
        try:
            # unlike Mosaic, we can't depend on platesolve to find star, so all movement is by simple motor movement
            center_RA = params["ra"]
            center_Dec = params["dec"]
            is_j2000 = params["is_j2000"]
            target_name = params["target_name"]
            exposure_time_per_segment = params["panel_time_sec"]
            stack_params: StartStackParams = {"gain": params["gain"], "restart": True}
            spacing = [5.3, 6.2, 6.5, 7.1, 8.0, 8.9, 9.2, 9.8]
            is_LP = [False, False, True, False, False, False, True, False]
            num_segments = len(spacing)

            parsed_coord = Util.parse_coordinate(is_j2000, center_RA, center_Dec)
            center_RA = parsed_coord.ra.hour
            center_Dec = parsed_coord.dec.deg

            # 60s for the star
            time_remaining = exposure_time_per_segment * num_segments + 60.0

            item_state: SchedulerItemState = {
                "type": "spectra",
                "schedule_item_id": self.schedule["current_item_id"],
                "target_name": target_name,
                "action": "slew to target",
                "item_total_time_s": time_remaining,
                "item_remaining_time_s": time_remaining,
            }
            self.update_scheduler_state_obj(item_state)

            if center_RA < 0:
                center_RA = self.ra
                center_Dec = self.dec
            else:
                if self._item_cancelled() or not self._slew_to_ra_dec(
                    [center_RA, center_Dec]
                ):
                    return

            if self._item_cancelled():
                return
            self.set_target_name(target_name + "_star")
            item_state["action"] = "stack for reference star for 60 seconds"
            if not self._capture_panel(stack_params, 60, time_remaining):
                return
            time_remaining -= 60

            # capture spectra
            for index, offset in enumerate(spacing):
                if self._item_cancelled():
                    return
                self.send_message_param_sync(
                    {
                        "method": "set_setting",
                        "params": {"stack_lenhance": is_LP[index]},
                    }
                )
                if self._item_cancelled() or not self._slew_to_ra_dec(
                    [center_RA, center_Dec + offset]
                ):
                    return
                self.set_target_name(target_name + "_spec_" + str(index + 1))
                item_state["action"] = f"stack for spectra at spacing index {index}"
                if not self._capture_panel(
                    stack_params, exposure_time_per_segment, time_remaining
                ):
                    return
                time_remaining -= exposure_time_per_segment

            self.logger.info("Finished spectra mosaic.")
            self.event_state["scheduler"]["cur_scheduler_item"][
                "item_remaining_time_s"
            ] = 0
            self.event_state["scheduler"]["cur_scheduler_item"]["action"] = "complete"
        finally:
            self.is_cur_scheduler_item_working = False

    # {"target_name":"kai_Vega", "ra":-1.0, "dec":-1.0, "is_use_lp_filter_too":true, "panel_time_sec":600, "grating_lines":300}
    def start_spectra_item(self, params):
        self.is_cur_scheduler_item_working = False
        if self._item_cancelled():
            self.logger.info("Run Scheduler is stopping")
            return
        self.is_cur_scheduler_item_working = True
        self.mosaic_thread = threading.Thread(
            name=f"spectra-thread:{self.device_name}",
            target=self._motion.bind(lambda: self.spectra_thread_fn(params)),
        )
        self.mosaic_thread.start()
        return "spectra mosiac started"

    def mosaic_goto_inner_worker(
        self,
        cur_ra: float,
        cur_dec: float,
        save_target_name: str,
        is_use_autofocus: bool,
        is_use_LP_filter: bool,
        mosaic: Optional[dict[str, float]] = None,
    ) -> bool:
        goto_params: dict[str, Any] = {
            "ra": cur_ra,
            "dec": cur_dec,
            "is_j2000": False,
            "target_name": save_target_name,
        }
        if mosaic:
            goto_params["mosaic"] = mosaic
        result = self.goto_target(goto_params)
        if result:
            result = self.wait_end_op("goto_target")

        self.logger.info(f"Goto operation finished with result code: {result}")
        if not result:
            self.logger.info("Goto failed.")
            return False

        time.sleep(3)

        self.send_message_param_sync(
            {"method": "set_setting", "params": {"stack_lenhance": is_use_LP_filter}}
        )
        if is_use_autofocus:
            self.event_state["scheduler"]["cur_scheduler_item"]["action"] = (
                "auto focusing"
            )
            result = self.try_auto_focus(2)
        if not result:
            self.logger.info(
                "Failed to auto focus, but will continue to image panel anyway."
            )
            result = True
        return result

    def mosaic_thread_fn(
        self,
        target_name,
        center_RA,
        center_Dec,
        is_use_LP_filter,
        panel_time_sec,
        nRA,
        nDec,
        overlap_percent,
        gain,
        is_use_autofocus,
        selected_panels,
        num_tries,
        retry_wait_s,
        stack_type="DeepSky",
        check_horizon=False,
    ):
        try:
            spacing_result = Util.mosaic_next_center_spacing(
                center_RA, center_Dec, overlap_percent
            )
            delta_RA = spacing_result[0]
            delta_Dec = spacing_result[1]

            num_panels = nRA * nDec
            is_use_selected_panels = not selected_panels == ""
            if is_use_selected_panels:
                panel_set = selected_panels.split(";")
                num_panels = len(panel_set)
            else:
                panel_set = []

            # adjust mosaic center if num panels is even
            if nRA % 2 == 0:
                center_RA += delta_RA / 2
            if nDec % 2 == 0:
                center_Dec += delta_Dec / 2

            sleep_time_per_panel = panel_time_sec

            item_remaining_time_s = sleep_time_per_panel * num_panels
            item_state: SchedulerItemState = {
                "type": "mosaic",
                "schedule_item_id": self.schedule["current_item_id"],
                "target_name": target_name,
                "action": "start",
                "item_total_time_s": item_remaining_time_s,
                "item_remaining_time_s": item_remaining_time_s,
            }
            self.update_scheduler_state_obj(item_state)

            cur_dec = center_Dec - int(nDec / 2) * delta_Dec
            for index_dec in range(nDec):
                spacing_result = Util.mosaic_next_center_spacing(
                    center_RA, cur_dec, overlap_percent
                )
                delta_RA = spacing_result[0]
                cur_ra = center_RA - int(nRA / 2) * spacing_result[0]
                for index_ra in range(nRA):
                    if self.schedule["state"] != "working":
                        self.logger.info("Mosaic mode was requested to stop. Stopping")
                        return
                    if self.schedule["is_skip_requested"]:
                        self.logger.info(
                            "current mosaic was requested to skip. Stopping at current mosaic."
                        )
                        return

                    # check if we are doing a subset of the panels
                    panel_string = str(index_ra + 1) + str(index_dec + 1)
                    if is_use_selected_panels and panel_string not in panel_set:
                        cur_ra += delta_RA
                        continue

                    # The item check covers the centre; a panel of a larger
                    # mosaic can still be hidden, and its goto or plate-solve
                    # would fail: skip it, checked when its turn comes.
                    if (
                        check_horizon
                        and nRA * nDec > 1
                        and self.is_panel_hidden_by_horizon(
                            f"{target_name}_{panel_string}", cur_ra, cur_dec
                        )
                    ):
                        self.event_state["scheduler"]["cur_scheduler_item"][
                            "action"
                        ] = f"panel {panel_string} skipped: below the local horizon"
                        cur_ra += delta_RA
                        continue

                    self.event_state["scheduler"]["cur_scheduler_item"][
                        "cur_ra_panel_num"
                    ] = index_ra + 1
                    self.event_state["scheduler"]["cur_scheduler_item"][
                        "cur_dec_panel_num"
                    ] = index_dec + 1

                    if nRA == 1 and nDec == 1:
                        save_target_name = target_name
                    else:
                        save_target_name = target_name + "_" + panel_string

                    self.logger.info(
                        "Stacking operation started for " + save_target_name
                    )
                    self.logger.info(
                        "mosaic goto for panel %s, to location %s",
                        panel_string,
                        (cur_ra, cur_dec),
                    )

                    # set_settings(x_stack_l, x_continuous, d_pix, d_interval, d_enable, l_enhance, heater_enable):
                    # TODO: Need to set correct parameters
                    self.send_message_param_sync(
                        {"method": "set_setting", "params": {"stack_lenhance": False}}
                    )

                    for try_index in range(num_tries):
                        if self._item_cancelled():
                            return
                        try_count = try_index + 1
                        self.event_state["scheduler"]["cur_scheduler_item"][
                            "action"
                        ] = f"attempt #{try_count} slewing to target panel centered at {cur_ra:.2f}, {cur_dec:.2f}"
                        self.logger.info(
                            f"Trying to readch target, attempt #{try_count}"
                        )
                        result = self.mosaic_goto_inner_worker(
                            cur_ra,
                            cur_dec,
                            save_target_name,
                            is_use_autofocus,
                            is_use_LP_filter,
                        )
                        if result:
                            break
                        else:
                            if try_count < num_tries:
                                # wait as requested before the next try
                                for i in range(round(retry_wait_s / 5)):
                                    if self._item_cancelled():
                                        self.logger.info(
                                            "Scheduler was requested to stop. Stopping at current mosaic."
                                        )
                                        self.event_state["scheduler"][
                                            "cur_scheduler_item"
                                        ][
                                            "action"
                                        ] = "Scheduler was requested to stop. Stopping at current mosaic."
                                        return
                                    else:
                                        waited_time = i * 5
                                        msg = f"waited {waited_time}s of requested {retry_wait_s}s before retry GOTO target."
                                        self.logger.info(msg)
                                        self.event_state["scheduler"][
                                            "cur_scheduler_item"
                                        ]["action"] = msg
                                    time.sleep(5)

                    # if we failed goto
                    if not result:
                        msg = f"Failed to goto target after {num_tries} tries."
                        self.logger.warning(msg)
                        self.event_state["scheduler"]["cur_scheduler_item"][
                            "action"
                        ] = msg

                        cur_ra += delta_RA
                        continue

                    msg = f"stacking the panel for {sleep_time_per_panel} seconds"
                    self.logger.info(msg)
                    self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg

                    # be sure we are using the right target name before we stack
                    self.set_target_name(save_target_name)

                    captured = self._capture_panel(
                        {"gain": gain, "restart": True, "stack_type": stack_type},
                        sleep_time_per_panel,
                        item_remaining_time_s,
                    )
                    item_remaining_time_s -= sleep_time_per_panel
                    if not captured:
                        if self._item_cancelled():
                            return
                        cur_ra += delta_RA
                        continue

                    msg = "Stacking operation finished " + save_target_name
                    self.logger.info(msg)
                    self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
                    cur_ra += delta_RA
                cur_dec += delta_Dec
            self.logger.info("Finished mosaic.")
            self.event_state["scheduler"]["cur_scheduler_item"][
                "item_remaining_time_s"
            ] = 0
            self.event_state["scheduler"]["cur_scheduler_item"]["action"] = "complete"
        finally:
            self.is_cur_scheduler_item_working = False

    def start_mosaic_item(self, params: dict[str, Any]) -> None:
        self.is_cur_scheduler_item_working = False

        if self._item_cancelled():
            self.logger.info("Run Scheduler is stopping")
            return

        target_name = params["target_name"]
        center_RA = params["ra"]
        center_Dec = params["dec"]
        is_j2000 = params["is_j2000"]
        is_use_LP_filter = params["is_use_lp_filter"]
        if "panel_time_sec" not in params:
            self.logger.error(
                "Mosaic schedule spec has changed. Use panel_time_sec instad of session_time_sec to specify length of capture."
            )
            panel_time_sec = params["session_time_sec"]
        else:
            panel_time_sec = params["panel_time_sec"]
        nRA = params["ra_num"]
        nDec = params["dec_num"]
        overlap_percent = params["panel_overlap_percent"]
        gain = params["gain"]
        is_use_autofocus = params.get("is_use_autofocus", False)
        selected_panels = params.get("selected_panels", "")
        num_tries = params.get("num_tries", 1)
        retry_wait_s = params.get("retry_wait_s", 300)
        stack_type = params.get("stack_type", "DeepSky")

        # verify mosaic pattern
        if nRA < 1 or nDec < 0:
            self.logger.info(
                "Mosaic size is invalid. Moving to next schedule item if any."
            )
            return

        if not isinstance(center_RA, str) and center_RA == -1 and center_Dec == -1:
            center_RA = self.ra
            center_Dec = self.dec
            is_j2000 = False

        parsed_coord = Util.parse_coordinate(is_j2000, center_RA, center_Dec)
        center_RA = parsed_coord.ra.hour
        center_Dec = parsed_coord.dec.deg

        if not self._at_current_position(params) and self.is_hidden_by_horizon(
            target_name, parsed_coord
        ):
            self._publish_skipped_item("mosaic", target_name)
            return

        response = self.send_message_param_sync({"method": "get_setting"})
        result = response["result"]
        self.logger.info(f"get_setting response: {result}")

        # print input requests
        self.logger.info("received parameters:")
        self.logger.info(f"Firmware version: {self.firmware_ver_int}")
        self.logger.info("  target        : " + target_name)
        self.logger.info("  RA            : %s", center_RA)
        self.logger.info("  Dec           : %s", center_Dec)
        self.logger.info("  from RA       : %s", self.ra)
        self.logger.info("  from Dec      : %s", self.dec)
        self.logger.info("  use LP filter : %s", is_use_LP_filter)
        self.logger.info("  panel time (s): %s", panel_time_sec)
        self.logger.info("  RA num panels : %s", nRA)
        self.logger.info("  Dec num panels: %s", nDec)
        self.logger.info("  overlap %%    : %s", overlap_percent)
        self.logger.info("  gain          : %s", gain)
        self.logger.info(
            "  exposure time : %s", result.get("exp_ms", {}).get("stack_l", "N/A")
        )
        self.logger.info(
            "  dither pixLen : %s", result.get("stack_dither", {}).get("pix", "N/A")
        )
        self.logger.info(
            "  dither interv : %s",
            result.get("stack_dither", {}).get("interval", "N/A"),
        )
        self.logger.info("  use autofocus : %s", is_use_autofocus)
        self.logger.info("  select panels : %s", selected_panels)
        self.logger.info("  # goto tries  : %s", num_tries)
        self.logger.info("  retry wait sec: %s", retry_wait_s)

        self.is_cur_scheduler_item_working = True
        self.mosaic_thread = threading.Thread(
            target=self._motion.bind(
                lambda: self.mosaic_thread_fn(
                    target_name,
                    center_RA,
                    center_Dec,
                    is_use_LP_filter,
                    panel_time_sec,
                    nRA,
                    nDec,
                    overlap_percent,
                    gain,
                    is_use_autofocus,
                    selected_panels,
                    num_tries,
                    retry_wait_s,
                    stack_type,
                    check_horizon=not self._at_current_position(params),
                )
            )
        )
        self.mosaic_thread.name = f"MosaicThread:{self.device_name}"
        self.mosaic_thread.start()
        return

    def start_framed_mosaic_item(self, params: dict[str, Any]) -> None:
        self.is_cur_scheduler_item_working = False

        if self._item_cancelled():
            self.logger.info("Run Scheduler is stopping")
            return

        target_name = params["target_name"]
        center_RA = params["ra"]
        center_Dec = params["dec"]
        is_j2000 = params["is_j2000"]
        is_use_LP_filter = params["is_use_lp_filter"]
        panel_time_sec = params["panel_time_sec"]
        mosaic_scale = params.get("mosaic_scale", 1.0)
        mosaic_angle = params.get("mosaic_angle", 0.0)
        gain = params["gain"]
        is_use_autofocus = params.get("is_use_autofocus", False)
        num_tries = params.get("num_tries", 1)
        retry_wait_s = params.get("retry_wait_s", 300)
        stack_type = params.get("stack_type", "DeepSky")

        if mosaic_scale < 1.0 or mosaic_scale > 4.0:
            self.logger.info(
                "Framed mosaic scale is invalid. Moving to next schedule item if any."
            )
            return
        if mosaic_angle < -90 or mosaic_angle > 90:
            self.logger.info(
                "Framed mosaic angle is invalid. Moving to next schedule item if any."
            )
            return

        if not isinstance(center_RA, str) and center_RA == -1 and center_Dec == -1:
            center_RA = self.ra
            center_Dec = self.dec
            is_j2000 = False

        parsed_coord = Util.parse_coordinate(is_j2000, center_RA, center_Dec)
        center_RA = parsed_coord.ra.hour
        center_Dec = parsed_coord.dec.deg

        if not self._at_current_position(params) and self.is_hidden_by_horizon(
            target_name, parsed_coord
        ):
            self._publish_skipped_item("framed_mosaic", target_name)
            return

        self.logger.info("received framed mosaic parameters:")
        self.logger.info("  target        : " + target_name)
        self.logger.info("  RA            : %s", center_RA)
        self.logger.info("  Dec           : %s", center_Dec)
        self.logger.info("  scale         : %s", mosaic_scale)
        self.logger.info("  angle         : %s", mosaic_angle)
        self.logger.info("  panel time (s): %s", panel_time_sec)

        self.is_cur_scheduler_item_working = True
        self.framed_mosaic_thread = threading.Thread(
            target=self._motion.bind(
                lambda: self.framed_mosaic_thread_fn(
                    target_name,
                    center_RA,
                    center_Dec,
                    is_use_LP_filter,
                    panel_time_sec,
                    mosaic_scale,
                    mosaic_angle,
                    gain,
                    is_use_autofocus,
                    num_tries,
                    retry_wait_s,
                    stack_type,
                )
            )
        )
        self.framed_mosaic_thread.name = f"FramedMosaicThread:{self.device_name}"
        self.framed_mosaic_thread.start()

    def framed_mosaic_thread_fn(
        self,
        target_name,
        center_RA,
        center_Dec,
        is_use_LP_filter,
        panel_time_sec,
        mosaic_scale,
        mosaic_angle,
        gain,
        is_use_autofocus,
        num_tries,
        retry_wait_s,
        stack_type="DeepSky",
    ):
        try:
            total_time_s = panel_time_sec
            item_state: SchedulerItemState = {
                "type": "framed_mosaic",
                "schedule_item_id": self.schedule["current_item_id"],
                "target_name": target_name,
                "action": "start",
                "item_total_time_s": total_time_s,
                "item_remaining_time_s": total_time_s,
            }
            self.update_scheduler_state_obj(item_state)

            self.send_message_param_sync(
                {
                    "method": "set_setting",
                    "params": {"stack_lenhance": is_use_LP_filter},
                }
            )

            result = False
            for try_index in range(num_tries):
                if self._item_cancelled():
                    return
                try_count = try_index + 1
                self.event_state["scheduler"]["cur_scheduler_item"]["action"] = (
                    f"attempt #{try_count} slewing to target centered at "
                    f"{center_RA:.2f}, {center_Dec:.2f}"
                )
                self.logger.info(f"Trying to reach target, attempt #{try_count}")
                result = self.mosaic_goto_inner_worker(
                    center_RA,
                    center_Dec,
                    target_name,
                    is_use_autofocus,
                    is_use_LP_filter,
                    mosaic={
                        "scale": mosaic_scale,
                        "angle": mosaic_angle,
                        "star_map_angle": 0.0,
                    },
                )
                if result:
                    break
                if try_count < num_tries:
                    for i in range(round(retry_wait_s / 5)):
                        if self._item_cancelled():
                            self.logger.info(
                                "Scheduler was requested to stop. Stopping at current framed mosaic."
                            )
                            return
                        waited_time = i * 5
                        msg = f"waited {waited_time}s of requested {retry_wait_s}s before retry GOTO target."
                        self.logger.info(msg)
                        self.event_state["scheduler"]["cur_scheduler_item"][
                            "action"
                        ] = msg
                        time.sleep(5)

            if not result:
                msg = f"Failed to goto target after {num_tries} tries."
                self.logger.warning(msg)
                self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
                return

            self.send_message_param_sync(
                {
                    "method": "set_setting",
                    "params": {
                        # Kept for older firmware. On 9.x this call only
                        # estimates hours; the frame itself rides on the goto.
                        "mosaic": {"scale": mosaic_scale, "angle": mosaic_angle}
                    },
                }
            )
            try:
                msg = f"stacking the framed mosaic for {panel_time_sec} seconds"
                self.logger.info(msg)
                self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg

                self.set_target_name(target_name)

                if not self._capture_panel(
                    {"gain": gain, "restart": True, "stack_type": stack_type},
                    total_time_s,
                    total_time_s,
                ):
                    return
                msg = "Framed mosaic stacking operation finished " + target_name
                self.logger.info(msg)
                self.event_state["scheduler"]["cur_scheduler_item"]["action"] = msg
            finally:
                self.send_message_param_sync(
                    {
                        "method": "set_setting",
                        "params": {"mosaic": {"scale": 1.0, "angle": 0.0}},
                    }
                )

            self.event_state["scheduler"]["cur_scheduler_item"]["action"] = "complete"
        finally:
            self.is_cur_scheduler_item_working = False

    def get_schedule(self, params):
        if "schedule_id" in params:
            if self.schedule["schedule_id"] != params["schedule_id"]:
                return {}

        return self.schedule

    def create_schedule(self, params):
        with self._admission_lock:
            if (
                self.schedule["state"] not in ("stopped", "complete")
                or self._scheduler_thread_alive()
            ):
                return "scheduler is still active"
            self.schedule["schedule_id"] = params.get("schedule_id", str(uuid.uuid4()))
            self.schedule["state"] = "stopped"
            self.schedule["list"].clear()
            return self.schedule

    def construct_schedule_item(self, params):
        item = params.copy()
        if item["action"] == "start_mosaic":
            mosaic_params = item["params"]
            if isinstance(mosaic_params["ra"], str):
                # try to trim the seconds to 1 decimal
                mosaic_params["ra"] = Util.trim_seconds(mosaic_params["ra"])
                mosaic_params["dec"] = Util.trim_seconds(mosaic_params["dec"])
            elif isinstance(mosaic_params["ra"], float):
                if mosaic_params["ra"] < 0:
                    mosaic_params["ra"] = self.ra
                    mosaic_params["dec"] = self.dec
                    mosaic_params["is_j2000"] = False
                mosaic_params["ra"] = round(mosaic_params["ra"], 4)
                mosaic_params["dec"] = round(mosaic_params["dec"], 4)
        self._normalize_mosaic_time(item)
        item["schedule_item_id"] = str(uuid.uuid4())
        return item

    def _normalize_mosaic_time(self, item):
        # Legacy device schedules store per-panel seconds under session_time_sec.
        # Only the CLI and CSV input use a total time that needs dividing.
        if item.get("action") not in ("start_mosaic", "start_framed_mosaic"):
            return
        params = item.get("params")
        if (
            isinstance(params, dict)
            and "panel_time_sec" not in params
            and "session_time_sec" in params
        ):
            self.logger.warning(
                "%s item has session_time_sec but no panel_time_sec; "
                "using it as panel_time_sec. Send panel_time_sec instead.",
                item["action"],
            )
            params["panel_time_sec"] = params["session_time_sec"]

    def add_schedule_item(self, params) -> Schedule:
        new_item = self.construct_schedule_item(params)
        self.schedule["list"].append(new_item)
        return self.schedule

    def replace_schedule_item(self, params):
        targeted_item_id = params["item_id"]
        index = 0
        if self.schedule["state"] in ("starting", "working", "stopping"):
            active_schedule_item_id = self.schedule["current_item_id"]
            reached_cur_item = False
            while index < len(self.schedule["list"]) and not reached_cur_item:
                item_id = self.schedule["list"][index].get(
                    "schedule_item_id", "UNKNOWN"
                )
                if item_id == targeted_item_id:
                    self.logger.warning(
                        "Cannot insert schedule item that has already been executed"
                    )
                    return self.schedule
                if item_id == active_schedule_item_id:
                    reached_cur_item = True
                index += 1

        while index < len(self.schedule["list"]):
            item = self.schedule["list"][index]
            item_id = item.get("schedule_item_id", "UNKNOWN")
            if item_id == targeted_item_id:
                new_item = self.construct_schedule_item(params)
                self.schedule["list"][index] = new_item
                break
            index += 1
        return self.schedule

    def insert_schedule_item_before(self, params):
        targeted_item_id = params["before_id"]
        if not targeted_item_id:
            return self.add_schedule_item(params)
        index = 0
        if self.schedule["state"] in ("starting", "working", "stopping"):
            active_schedule_item_id = self.schedule["current_item_id"]
            reached_cur_item = False
            while index < len(self.schedule["list"]) and not reached_cur_item:
                item_id = self.schedule["list"][index].get(
                    "schedule_item_id", "UNKNOWN"
                )
                if item_id == targeted_item_id:
                    self.logger.warning(
                        "Cannot insert schedule item that has already been executed"
                    )
                    return self.schedule
                if item_id == active_schedule_item_id:
                    reached_cur_item = True
                index += 1
        while index < len(self.schedule["list"]):
            item = self.schedule["list"][index]
            item_id = item.get("schedule_item_id", "UNKNOWN")
            if item_id == targeted_item_id:
                new_item = self.construct_schedule_item(params)
                self.schedule["list"].insert(index, new_item)
                break
            index += 1
        return self.schedule

    def remove_schedule_item(self, params):
        targeted_item_id = params["schedule_item_id"]
        index = 0
        if self.schedule["state"] in ("starting", "working", "stopping"):
            active_schedule_item_id = self.schedule["current_item_id"]
            reached_cur_item = False
            while index < len(self.schedule["list"]) and not reached_cur_item:
                item_id = self.schedule["list"][index].get(
                    "schedule_item_id", "UNKNOWN"
                )
                if item_id == targeted_item_id:
                    self.logger.warning(
                        "Cannot remove schedule item that has already been executed"
                    )
                    return self.schedule
                if item_id == active_schedule_item_id:
                    reached_cur_item = True
                index += 1
        while index < len(self.schedule["list"]):
            item = self.schedule["list"][index]
            item_id = item.get("schedule_item_id", "UNKNOWN")
            if item_id == targeted_item_id:
                self.schedule["list"].remove(item)
                break
            index += 1
        return self.schedule

    def export_schedule(self, params):
        filepath = params["filepath"]
        with open(filepath, "w") as fp:
            json.dump(self.schedule, fp, indent=4, cls=DequeEncoder)
        return self.schedule

    def import_schedule(self, params):
        if self.schedule["state"] != "stopped" and self.schedule["state"] != "complete":
            return self.json_result(
                "import_schedule",
                -1,
                "An existing scheduler is active. Returned with no action.",
            )
        filepath = params["filepath"]
        is_retain_state = params["is_retain_state"]
        with open(filepath, "r") as f:
            schedule = json.load(f)
        schedule["list"] = collections.deque(schedule["list"])

        # ensure all required fields are present and set to default values
        schedule["version"] = "1.0"
        schedule["Event"] = "Scheduler"
        schedule["state"] = "stopped"
        schedule["is_stacking_paused"] = False
        schedule["is_stacking"] = False
        schedule["is_skip_requested"] = False
        schedule["current_item_id"] = ""
        schedule["item_number"] = 9999

        if not is_retain_state:
            schedule["schedule_id"] = str(uuid.uuid4())
        for item in schedule["list"]:
            self._normalize_mosaic_time(item)
            if not is_retain_state:
                item["schedule_item_id"] = str(uuid.uuid4())
        # Loading a file can take time. Do not overwrite a run that started
        # during the read or whose worker has yet to publish its state.
        with self._admission_lock:
            if (
                self.schedule["state"] not in ("stopped", "complete")
                or self._scheduler_thread_alive()
            ):
                return self.json_result(
                    "import_schedule",
                    -1,
                    "An existing scheduler is active. Returned with no action.",
                )
            self.schedule = schedule
            return self.schedule

    def start_mosaic(self, params):
        return self._start_schedule(params, "start_mosaic")

    def start_spectra(self, params):
        return self._start_schedule(params, "start_spectra")

    def start_framed_mosaic(self, params):
        return self._start_schedule(params, "start_framed_mosaic")

    def json_result(self, command_name, code, result):
        if code != 0:
            self.logger.warning(
                f"Returning not normal result for command {command_name}, code: {code}, result: {result}."
            )
        else:
            self.logger.debug(
                f"Returning result for command {command_name}, code: {code}, result: {result}."
            )

        return {
            "jsonrpc": "2.0",
            "TimeStamp": time.time(),
            "command": command_name,
            "code": code,
            "result": result,
        }

    def adjust_focus(self, num_steps):
        response = self.send_message_param_sync({"method": "get_focuser_position"})
        cur_step_value = response["result"]
        self.logger.info(
            f"Adjusting focus by {num_steps} steps from current value of {cur_step_value}"
        )
        response = self.send_message_param_sync(
            {
                "method": "move_focuser",
                "params": {"step": cur_step_value + num_steps, "ret_step": True},
            }
        )
        time.sleep(2)
        response = self.send_message_param_sync({"method": "get_focuser_position"})
        cur_step_value = response["result"]
        result = f"Final focus position: {cur_step_value}"
        self.logger.info(result)
        return result

    def reset_scheduler_cur_item(self, params=None):
        self.event_state["scheduler"] = {
            "cur_scheduler_item": {"type": "", "schedule_item_id": "", "action": ""}
        }
        return

    def _scheduler_thread_alive(self):
        return self.scheduler_thread is not None and self.scheduler_thread.is_alive()

    def _scheduler_winding_down_result(self):
        return self.json_result(
            "start_scheduler",
            -1,
            "Scheduler thread is still winding down. Please wait a moment and try again.",
        )

    def start_scheduler(self, params):
        return self._start_schedule(params)

    def _start_schedule(self, params, capture_action=None):
        with self._admission_lock:
            if (
                capture_action is None
                and "schedule_id" in params
                and params["schedule_id"] != self.schedule["schedule_id"]
            ):
                return self.json_result(
                    "start_scheduler",
                    0,
                    f"Schedule with id {params['schedule_id']} did not match this device's schedule. Returned with no action.",
                )
            if not self.is_client_master():
                return self.json_result(
                    "start_scheduler",
                    -1,
                    "This device cannot be controlled. Grab the control first.",
                )
            if self.schedule["state"] not in ("stopped", "complete"):
                return self.json_result(
                    capture_action or "start_scheduler",
                    -1,
                    "An existing scheduler is active. Returned with no action.",
                )
            if self._scheduler_thread_alive():
                return self._scheduler_winding_down_result()

            # Build a shortcut's replacement off to the side. Preserve the
            # previous queue on invalid input or failure to launch a thread.
            schedule = self.schedule.copy()
            if capture_action:
                try:
                    item = self.construct_schedule_item(
                        {"action": capture_action, "params": copy.deepcopy(params)}
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    return self.json_result(
                        capture_action, -1, f"Invalid capture: {exc}"
                    )
                schedule["schedule_id"] = params.get("schedule_id", str(uuid.uuid4()))
                schedule["list"] = collections.deque([item])

            return self._launch_scheduler(
                schedule,
                1 if capture_action else params.get("start_item", 1),
                self.scheduler_thread_fn,
            )

    def _launch_scheduler(self, schedule, item_number, target):
        """Publish a cancellable run under _admission_lock before dispatch."""
        if self._stack_uncertain:
            return self.json_result(
                "start_scheduler", -1, "Confirm stack stop before restarting."
            )
        schedule.update(
            state="starting",
            item_number=item_number,
            current_item_id="",
            is_skip_requested=False,
            is_stacking=False,
            is_stacking_paused=False,
        )
        cancelled = threading.Event()
        try:
            operation = self.begin_motion()
        except RuntimeError as exc:
            return self.json_result("start_scheduler", -1, str(exc))

        def run():
            try:
                with self._motion.operation(operation):
                    self._run_schedule(cancelled, target)
            except RuntimeError:
                if not cancelled.is_set():
                    raise
            finally:
                self._motion.release(operation)

        worker = threading.Thread(target=run)
        worker.daemon = True
        worker.name = f"SchedulerThread:{self.device_name}"
        previous = self.schedule
        self.schedule = schedule
        self._scheduler_cancelled = cancelled
        self.scheduler_thread = worker
        try:
            worker.start()
        except RuntimeError as exc:
            self._motion.release(operation)
            cancelled.set()
            self.schedule = previous
            self.scheduler_thread = None
            return self.json_result("start_scheduler", -1, str(exc))
        return schedule

    def _run_schedule(self, cancelled, target):
        with self._admission_lock:
            if cancelled.is_set() or cancelled is not self._scheduler_cancelled:
                return
            self.schedule["state"] = "working"
        try:
            target()
        except Exception as exc:
            self.logger.error("Scheduler failed: %s", exc, exc_info=True)
            with self._admission_lock:
                self.schedule.update(state="stopped", current_item_id="", item_number=0)
                self.is_cur_scheduler_item_working = False

    # scheduler state example: {"state":"working", "schedule_id":"abcdefg",
    #       "result":0, "error":"dummy error",
    #       "cur_schedule_item":{   "type":"mosaic", "schedule_item_GUID":"abcde", "state":"working",
    #                               "stack_status":{"target_name":"test_target", "stack_count": 23, "rejected_count": 2},
    #                               "item_elapsed_time_s":123, "item_remaining_time":-1}
    #       }

    def scheduler_thread_fn(self):
        def update_time():
            threading.current_thread().last_run = datetime.now()

        self.logger.info(
            f"start run scheduler with seestar_alp version {Version.app_version}"
        )

        if self._scheduler_cancelled.is_set():
            return
        issue_shutdown = False
        self.play_sound(80)
        self.logger.info(
            f"schedule started from item {self.schedule['item_number']}..."
        )
        index = self.schedule["item_number"] - 1
        while index < len(self.schedule["list"]):
            update_time()
            if self.schedule["state"] != "working":
                break
            cur_schedule_item = self.schedule["list"][index]
            self.schedule["current_item_id"] = cur_schedule_item.get(
                "schedule_item_id", "UNKNOWN"
            )
            self.schedule["item_number"] = index + 1
            action = cur_schedule_item["action"]
            if action == "start_mosaic":
                self.start_mosaic_item(cur_schedule_item["params"])
                while self.is_cur_scheduler_item_working:
                    update_time()
                    time.sleep(2)
            elif action == "start_framed_mosaic":
                self.start_framed_mosaic_item(cur_schedule_item["params"])
                while self.is_cur_scheduler_item_working:
                    update_time()
                    time.sleep(2)
            elif action == "start_spectra":
                self.start_spectra_item(cur_schedule_item["params"])
                while self.is_cur_scheduler_item_working:
                    update_time()
                    time.sleep(2)
            elif action == "auto_focus":
                item_state: SchedulerItemState = {
                    "type": "auto_focus",
                    "schedule_item_id": self.schedule["current_item_id"],
                    "action": "auto focus",
                }
                self.update_scheduler_state_obj(item_state)
                # Ensure the device is in star-view mode before requesting AF.
                # Newer firmware (7.06+) requires this; older firmware was lenient.
                self.send_message_param_sync(
                    {"method": "iscope_start_view", "params": {"mode": "star"}}
                )
                time.sleep(2)
                self.try_auto_focus(cur_schedule_item["params"]["try_count"])
            elif action == "adjust_focus":
                item_state: SchedulerItemState = {
                    "type": "adjust_focus",
                    "schedule_item_id": self.schedule["current_item_id"],
                    "action": "adjust focus",
                }
                self.update_scheduler_state_obj(item_state)
                self.adjust_focus(cur_schedule_item["params"]["steps"])
            elif action == "shutdown":
                item_state: SchedulerItemState = {
                    "type": "shut_down",
                    "schedule_item_id": self.schedule["current_item_id"],
                    "action": "shut down",
                }
                self.update_scheduler_state_obj(item_state)
                self.schedule["state"] = "stopped"
                issue_shutdown = True
                break
            elif action == "wait_for":
                sleep_time = cur_schedule_item["params"]["timer_sec"]
                item_state: SchedulerItemState = {
                    "type": "wait_for",
                    "schedule_item_id": self.schedule["current_item_id"],
                    "action": f"wait for {sleep_time} seconds",
                    "remaining s": sleep_time,
                }
                self.update_scheduler_state_obj(item_state)
                sleep_count = 0
                while sleep_count < sleep_time and self.schedule["state"] == "working":
                    if self.schedule["is_skip_requested"]:
                        self.logger.info("requested to skip. Stopping wait_for.")
                        break
                    update_time()
                    interval = min(5, sleep_time - sleep_count)
                    time.sleep(interval)
                    sleep_count += interval
                    self.event_state["scheduler"]["cur_scheduler_item"][
                        "remaining s"
                    ] = sleep_time - sleep_count

            elif action == "wait_until":
                wait_until_time = cur_schedule_item["params"]["local_time"].split(":")
                wait_until_hour = int(wait_until_time[0])
                wait_until_minute = int(wait_until_time[1])
                local_time = local_time = datetime.now()
                item_state: SchedulerItemState = {
                    "type": "wait_until",
                    "schedule_item_id": self.schedule["current_item_id"],
                    "action": f"wait until local time of {cur_schedule_item['params']['local_time']}",
                }
                self.update_scheduler_state_obj(item_state)
                while self.schedule["state"] == "working":
                    update_time()
                    local_time = datetime.now()
                    if (
                        local_time.hour == wait_until_hour
                        and local_time.minute == wait_until_minute
                    ):
                        break
                    elif self.schedule["is_skip_requested"]:
                        self.logger.info("requested to skip. Stopping wait_until.")
                        break
                    time.sleep(5)
                    self.event_state["scheduler"]["cur_scheduler_item"][
                        "current time"
                    ] = f"{local_time.hour:02d}:{local_time.minute:02d}"
            elif action == "start_up_sequence":
                item_state: SchedulerItemState = {
                    "type": "start up",
                    "schedule_item_id": self.schedule["current_item_id"],
                    "action": "start up",
                }
                self.update_scheduler_state_obj(item_state)
                # self.start_up_thread_fn(cur_schedule_item['params'])
                startup_thread = threading.Thread(
                    name=f"start-up-thread:{self.device_name}",
                    target=self._motion.bind(
                        lambda: self.start_up_thread_fn(
                            cur_schedule_item["params"], True
                        )
                    ),
                )
                startup_thread.start()
                time.sleep(2)
                while startup_thread.is_alive():
                    update_time()
                    time.sleep(2)
            elif action == "action_set_dew_heater":
                self.logger.info(
                    f"Trying to set dew heater to {cur_schedule_item['params']}"
                )
                self.action_set_dew_heater(cur_schedule_item["params"])
            elif action == "action_set_exposure":
                item_state: SchedulerItemState = {
                    "type": "action_set_exposure",
                    "schedule_item_id": self.schedule["current_item_id"],
                    "action": "set exposure",
                }
                self.update_scheduler_state_obj(item_state)
                self.logger.info(
                    f"Trying to set exposure to {cur_schedule_item['params']}"
                )
                self.action_set_exposure(cur_schedule_item["params"])
            else:
                if "params" in cur_schedule_item:
                    request: MessageParams = {
                        "method": action,
                        "params": cur_schedule_item["params"],
                    }
                else:
                    request: MessageParams = {"method": action}
                self.send_message_param_sync(request)
            index += 1
            self.schedule["is_skip_requested"] = False

        with self._admission_lock:
            if self.schedule["state"] == "working":
                self.schedule["state"] = "complete"
            self.schedule["current_item_id"] = ""
            self.schedule["item_number"] = 0
            if self._scheduler_cancelled.is_set():
                return
        self.logger.info("Scheduler finished.")
        self.play_sound(82)
        if issue_shutdown:
            time.sleep(20)
            self.send_message_param_sync({"method": "pi_shutdown"})

    def cancel_scheduler(self):
        """Emergency local cancellation. The watchdog owns the motor stop."""
        with self._admission_lock:
            self._scheduler_cancelled.set()
            if self.schedule["state"] in ("starting", "working", "stopping"):
                self.schedule.update(state="stopped", item_number=0, current_item_id="")
            if self.is_goto():
                event = self._goto.event if self._goto else "AutoGoto"
                self.mark_op_state(event, "cancel")

    def stop_scheduler(self, params=None):
        with self._admission_lock:
            if (
                params
                and params.get("schedule_id", self.schedule["schedule_id"])
                != self.schedule["schedule_id"]
            ):
                return self.json_result(
                    "stop_scheduler",
                    0,
                    f"Schedule with id {params['schedule_id']} did not match this device's schedule. Returned with no action.",
                )
            state = self.schedule["state"]
            if state not in ("starting", "working"):
                code, message = {
                    "complete": (-4, "Scheduler has already completed."),
                    "stopped": (-3, "Scheduler is not running."),
                }.get(state, (-5, f"Cannot stop scheduler in state {state}."))
                return self.json_result("stop_scheduler", code, message)

            self._scheduler_cancelled.set()
            if state == "starting":
                self._motion.preempt()
                self.schedule.update(state="stopped", item_number=0)
                return self.json_result(
                    "stop_scheduler", 0, "Scheduler stopped successfully."
                )
            self.schedule["state"] = "stopping"
            # A timed exposure owns its stop, including one started while
            # the stack RPC is still in flight.
            stop_stack = self._exposure is None and self.schedule["is_stacking"]
        try:
            self.stop_slew()
            if stop_stack:
                self.stop_stack()
            self.play_sound(83)
        finally:
            with self._admission_lock:
                self.schedule["state"] = "stopped"
        if self._stack_uncertain:
            return self.json_result("stop_scheduler", -1, "Stack stop unconfirmed.")
        return self.json_result("stop_scheduler", 0, "Scheduler stopped successfully.")

    def _record_event(self, name, data):
        with self.event_state_lock:
            self.event_state[name] = data
            command = self._goto
            if (
                command
                and command.event == name
                and command.terminal is None
                and data.get("state") in ("complete", "fail", "cancel", "stopped")
            ):
                command.terminal = data["state"]
                if command.operation:
                    self._motion.release(command.operation)

    def mark_op_state(self, in_op_name, state="stopped"):
        self._record_event(in_op_name, {"Event": in_op_name, "state": state})

    def wait_end_op(self, in_op_name, timeout_s=600):
        """Observe an operation already started by its caller, never restart it."""
        self.logger.info("Waiting for %s to finish.", in_op_name)
        deadline = time.monotonic() + timeout_s
        command = None
        if in_op_name == "goto_target":
            # Mosaic and spectra workers issue and wait on the same thread.
            # A new request may have replaced the public state in between.
            command = getattr(self._goto_waiter, "command", self._goto)
        while True:
            if command:
                with self._admission_lock:
                    if command.cancelled:
                        return False
                    if command.terminal:
                        return command.terminal == "complete"
                    if self._goto is not command:
                        return False
                    state = self.event_state.get(command.event, {}).get("state")
            elif in_op_name == "goto_target":
                if not self.is_goto():
                    return self.is_goto_completed_ok()
                state = "working"
            else:
                state = self.event_state.get(in_op_name, {}).get("state")
            if state in ("complete", "fail", "cancel", "stopped"):
                return state == "complete"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.logger.warning("Timed out waiting for %s.", in_op_name)
                if command:
                    self._reconcile_goto(command)
                return False
            time.sleep(min(1.0, remaining))

    # def sleep_with_heartbeat(self, in_sleep_time):
    #     stacking_timer = 0
    #     while stacking_timer < in_sleep_time:         # stacking time per segment
    #         stacking_timer += 1
    #         time.sleep(1)
    #         print(self.device_name, ": session elapsed ", str(stacking_timer) + "s of " + str(in_sleep_time) + "s", end= "\r")

    # def parse_ra_to_float(self, ra_string):
    #     # Split the RA string into hours, minutes, and seconds
    #     hours, minutes, seconds = map(float, ra_string.split(':'))

    #     # Convert to decimal degrees
    #     ra_decimal = hours + minutes / 60 + seconds / 3600

    #     return ra_decimal

    def parse_dec_to_float(self, dec_string):
        # Split the Dec string into degrees, minutes, and seconds
        if dec_string[0] == "-":
            sign = -1
            dec_string = dec_string[1:]
        else:
            sign = 1
        degrees, minutes, seconds = map(float, dec_string.split(":"))

        # Convert to decimal degrees
        dec_decimal = sign * (degrees + minutes / 60 + seconds / 3600)

        return dec_decimal

    def guest_mode_init(self):
        self.logger.info("guest_mode_init")
        if self.firmware_ver_int > 2300:
            # Indiscriminately try to grab the master cli
            self.send_message_param_sync(
                {
                    "method": "set_setting",
                    "params": {"master_cli": Config.init_guest_mode},
                }
            )
            # Set the cli name to the hostname of the machine
            host = socket.gethostname()
            if not host:
                host = "SSC"
            self.send_message_param_sync(
                {"method": "set_setting", "params": {"cli_name": f"{host}"}}
            )

    def event_callbacks_init(self, initial_state):
        self.logger.info(f"event_callback_init({self}, {initial_state})")
        self.event_callbacks: list[EventCallback] = [
            BatteryWatch(self, initial_state),
            # SensorTempWatch(self, initial_state)
        ]

        # read files in user_triggers subdir, and read json
        user_hooks = []
        for filename in os.listdir("user_hooks"):
            if filename.endswith(".conf") or filename.endswith(".hcon"):
                filepath = os.path.join("user_hooks", filename)
                try:
                    user_hooks.append(ConfigFactory.parse_file(filepath))
                except Exception:
                    self.logger.warning(
                        "Unable to decode user_hooks/{filename} - parsing error"
                    )
        for hook in user_hooks:
            if "events" in hook and "execute" in hook:
                self.event_callbacks.append(UserScriptEvent(self, initial_state, hook))

    def start_watch_thread(self):
        # only bail if is_watch_events is true
        if self.is_watch_events:
            return
        else:
            self.is_watch_events = True

            for i in range(3, 0, -1):
                if self.reconnect():
                    self.logger.info(f"{self.device_name} Connected")
                    break
                else:
                    self.logger.info(
                        f"{self.device_name} Connection Failed, is Seestar turned on?"
                    )
                    time.sleep(1)
            else:
                self.logger.info(
                    f"{self.device_name}: Could not establish connection to Seestar. Starting in offline mode"
                )

            try:
                # Start up heartbeat and receive threads

                self.get_msg_thread = threading.Thread(
                    target=self.receive_message_thread_fn, daemon=True
                )
                self.get_msg_thread.name = f"IncomingMsgThread:{self.device_name}"
                self.get_msg_thread.start()

                self.heartbeat_msg_thread = threading.Thread(
                    target=self.heartbeat_message_thread_fn, daemon=True
                )
                self.heartbeat_msg_thread.name = (
                    f"HeartbeatMsgThread:{self.device_name}"
                )
                # self.heartbeat_msg_thread.start()

                initial_state = self.send_message_param_sync(
                    {"method": "get_device_state"}
                )
                if self.firmware_ver_int == 0:
                    try:
                        self.firmware_ver_int = initial_state["result"]["device"][
                            "firmware_ver_int"
                        ]
                        self.logger.info(
                            f"Firmware version (watch init): {self.firmware_ver_int}"
                        )
                    except Exception:
                        pass
                # move start of heartbeat thread to here to avoid error with simulator
                self.heartbeat_msg_thread.start()

                self.guest_mode_init()
                self.event_callbacks_init(initial_state["result"])

            except Exception as ex:
                # todo : Disconnect socket and set is_watch_events false
                self.logger.error(
                    f"{self.device_name}: error during watch-thread startup sequence: {ex}"
                )

    def end_watch_thread(self):
        # Guard on is_watch_events, not is_connected: when startup comes up in
        # offline mode the receive/heartbeat threads are still running with
        # is_connected == False, and we must still be able to tear them down.
        if self.is_watch_events:
            self.logger.info("End watch thread!")
            self.is_watch_events = False
            self.get_msg_thread.join(timeout=7)
            self.heartbeat_msg_thread.join(timeout=7)
            self.disconnect()
            self.is_connected = False

    def get_events(self):
        while True:
            try:
                if len(self.event_queue) == 0:
                    time.sleep(0.1)
                    continue
                event = self.event_queue.popleft()
                try:
                    del event["Timestamp"]  # Safety first...
                except Exception:
                    pass
                # print(f"Fetched event {self.device_name}")
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-5]
                frame = (
                    b"data: <pre>"
                    + ts.encode("utf-8")
                    + b": "
                    + json.dumps(event).encode("utf-8")
                    + b"</pre>\n\n"
                )
                event_name = pydash.get(event, "Event")
                match event_name:
                    case "FocuserMove":
                        frame += (
                            b"event: focusMove\ndata: "
                            + str(event["position"]).encode("utf-8")
                            + b"\n\n"
                        )
                    case "PiStatus":
                        if "temp" in event:
                            frame += (
                                b"event: temp\ndata: "
                                + str(event["temp"]).encode("utf-8")
                                + b"\n\n"
                            )
                        if "battery_capacity" in event:
                            frame += (
                                b"event: battery_capacity\ndata: "
                                + str(event["battery_capacity"]).encode("utf-8")
                                + b"\n\n"
                            )
                    case "AviRecord":
                        avi_state = event.get("state", "cancel")
                        frame += (
                            b"event: video_record_status\ndata: "
                            + avi_state.encode("utf-8")
                            + b"\n\n"
                        )

                self.logger.debug(f"Event: {event_name}: {event}")

                yield frame
            except GeneratorExit:
                break
            except Exception:
                time.sleep(1)
