"""Tests for device.mount_client — the in-process mount seam.

Three concerns are covered:

1. Envelope equivalence — the same RPC issued through the real localhost
   HTTP path (AlpacaClient payload construction → the actual
   ``telescope.action`` server handler → ``.get("Value")`` unwrap) and
   through :class:`InProcessMount` against the same fake Seestar yields
   byte-identical caller-visible results. This empirically verifies the
   scout's claim that the HTTP round-trip is a pure identity transform, so
   the in-process shortcut is behaviour-identical.
2. Factory behaviour — :func:`get_mount_client` returns an in-process client
   only when the telescope is registered AND connected, and falls back to
   the HTTP client (unregistered, not-connected, force_http param, or the
   ``[mount_client] force_http`` config escape hatch).
3. Concurrent callers receive their own replies from a serializing fake.
   The simulator integration test exercises the real device locks and socket.
"""

from __future__ import annotations

import copy
import json
import logging
import threading
import time

import pytest

from device import exceptions as device_exceptions
from device import telescope
from device.alpaca_client import AlpacaClient
from device.mount_client import HttpMount, InProcessMount, get_mount_client
from device.shr import set_shr_logger

TID = 3


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class _NullLogger:
    def info(self, *a, **k):
        return None

    debug = warn = warning = error = info


class _CannedSeestar:
    """Fake Seestar whose ``send_message_param_sync`` records the payload it
    received and returns a fixed canned reply (independent of the input)."""

    def __init__(self, reply, connected: bool = True):
        self.is_connected = connected
        self.logger = _NullLogger()
        self.event_callbacks = []
        self.calls = []
        self._reply = reply

    def send_message_param_sync(self, data):
        # Snapshot the payload so later mutation can't perturb the record.
        self.calls.append(copy.deepcopy(data))
        return self._reply


class _RaisingSeestar:
    """Fake Seestar whose send raises — models the firmware/socket error
    the Alpaca handler swallows to a value-less MethodResponse."""

    def __init__(self, connected: bool = True):
        self.is_connected = connected
        self.logger = _NullLogger()
        self.event_callbacks = []

    def send_message_param_sync(self, data):
        raise RuntimeError("boom")


class _LockingSeestar:
    """Fake Seestar that models ``send_message_param``'s locked send region.

    A single test lock models the serialized socket write and tracks
    peak concurrency. Each reply echoes the caller's
    ``seq`` so cross-talk between concurrent callers is detectable.
    """

    def __init__(self, connected: bool = True):
        self.is_connected = connected
        self.logger = _NullLogger()
        self.event_callbacks = []
        self._send_lock = threading.RLock()
        self._in_critical = 0
        self.max_concurrency = 0
        self.calls = 0

    def send_message_param_sync(self, data):
        seq = data["params"]["seq"]
        with self._send_lock:
            self._in_critical += 1
            self.max_concurrency = max(self.max_concurrency, self._in_critical)
            # Widen the window so an unserialized send would be caught.
            time.sleep(0.0005)
            self._in_critical -= 1
            self.calls += 1
        return {"result": seq, "method": data["method"]}


class _Req:
    """Minimal falcon-Request stand-in for the PUT action handler, mirroring
    tests/test_telescope_action.py."""

    method = "PUT"
    remote_addr = "127.0.0.1"
    path = "/api/v1/telescope/%d/action" % TID
    query_string = ""

    def __init__(self, action_name, params):
        self._media = {
            "Action": action_name,
            "Parameters": json.dumps(params),
            "ClientID": "1",
            "ClientTransactionID": "2",
        }
        self.content_length = len(json.dumps(self._media))

    @property
    def media(self):
        return self._media

    def get_media(self):
        return self._media


class _Resp:
    def __init__(self):
        self.text = ""


@pytest.fixture(autouse=True)
def _isolate_registry():
    """Snapshot/restore the process-global device registry AND the module
    loggers so these tests (which register fakes and wire the loggers the
    real server path expects) never leak into or inherit from other tests."""
    from device import shr as device_shr

    saved_shr_logger = device_shr.logger
    saved_exc_logger = device_exceptions.logger
    set_shr_logger(logging.getLogger("test-mount-client"))
    device_exceptions.logger = _NullLogger()
    saved = dict(telescope.seestar_dev)
    telescope.seestar_dev.clear()
    try:
        yield
    finally:
        telescope.seestar_dev.clear()
        telescope.seestar_dev.update(saved)
        set_shr_logger(saved_shr_logger)
        device_exceptions.logger = saved_exc_logger


def _http_value(dev, method, params):
    """Drive the RPC through the real HTTP server path against ``dev`` and
    return the caller-visible value, exactly as AlpacaClient.method_sync
    would: build the same conditional payload, hand it to the actual
    telescope.action handler, then unwrap ``Value``."""
    telescope.seestar_dev.clear()
    telescope.seestar_dev[TID] = dev
    payload = {"method": method}
    if params is not None:
        payload["params"] = params
    if method == "scope_speed_move":
        # Compare worker traffic. Unreserved requests now undergo the manual
        # jog guard and return its checked result instead of a firmware reply.
        from device.motion_authority import MotionAuthority

        dev._motion = MotionAuthority(TID)
        payload["motion_session"] = dev._motion.claim()
    req = _Req("method_sync", payload)
    resp = _Resp()
    telescope.action().on_put(req, resp, devnum=TID)
    return json.loads(resp.text).get("Value")


# --------------------------------------------------------------------------
# Envelope equivalence
# --------------------------------------------------------------------------


def test_result_envelope_identical_no_params():
    canned = {
        "jsonrpc": "2.0",
        "Timestamp": "9507.243",
        "method": "scope_get_horiz_coord",
        "result": [45.0, -12.5],
        "code": 0,
        "id": 83,
    }
    dev_ip = _CannedSeestar(canned)
    ip_val = InProcessMount(dev_ip, TID).method_sync("scope_get_horiz_coord")

    dev_http = _CannedSeestar(canned)
    http_val = _http_value(dev_http, "scope_get_horiz_coord", None)

    assert ip_val == http_val == canned
    # Top-level result + Timestamp survive on both paths (measure_altaz_timed
    # relies on both).
    assert ip_val["result"] == [45.0, -12.5]
    assert ip_val.get("Timestamp") == "9507.243"
    # Identical payload reached send_message_param_sync; no "params" key when
    # params is None (the load-bearing conditional).
    assert dev_ip.calls == dev_http.calls == [{"method": "scope_get_horiz_coord"}]
    # In-process returns the live reply reference (the whole point — no copy).
    assert ip_val is canned


def test_result_envelope_identical_with_params():
    canned = {"result": None, "Timestamp": "1.0", "method": "scope_speed_move"}
    params = {"speed": 100, "angle": 90, "dur_sec": 5}

    dev_ip = _CannedSeestar(canned)
    ip_val = InProcessMount(dev_ip, TID).method_sync("scope_speed_move", params)

    dev_http = _CannedSeestar(canned)
    http_val = _http_value(dev_http, "scope_speed_move", params)

    assert ip_val == http_val == canned
    assert (
        dev_ip.calls
        == dev_http.calls
        == [{"method": "scope_speed_move", "params": params}]
    )


def test_payload_matches_alpaca_client_exactly():
    """The dict InProcessMount hands to send_message_param_sync is exactly the
    dict AlpacaClient.method_sync would PUT — including the None/bool params
    edge cases."""
    cases = [
        ("scope_get_horiz_coord", None),
        ("scope_speed_move", {"speed": 1, "angle": 0, "dur_sec": 1}),
        ("scope_set_track_state", True),
        ("get_device_state", {"keys": ["mount"]}),
    ]
    for method, params in cases:
        captured = []
        ac = AlpacaClient("127.0.0.1", 5555, TID)
        ac.action = lambda name, parameters, timeout=30.0, _c=captured: (
            _c.append(parameters),
            {"Value": None},
        )[1]
        ac.method_sync(method, params)

        dev = _CannedSeestar({"result": None})
        InProcessMount(dev, TID).method_sync(method, params)

        assert dev.calls[0] == captured[0], (method, params)


def test_send_exception_maps_to_none_both_paths():
    ip_val = InProcessMount(_RaisingSeestar(), TID).method_sync("scope_get_horiz_coord")
    http_val = _http_value(_RaisingSeestar(), "scope_get_horiz_coord", None)
    assert ip_val is None
    assert http_val is None


def test_timeout_dict_passes_through_both_paths():
    # send_message_param_sync returns a mutated dict (non-raising) on timeout.
    timeout_reply = {
        "method": "scope_get_horiz_coord",
        "result": "Error: Exceeded allotted wait time for result",
    }
    dev_ip = _CannedSeestar(timeout_reply)
    ip_val = InProcessMount(dev_ip, TID).method_sync("scope_get_horiz_coord")

    dev_http = _CannedSeestar(timeout_reply)
    http_val = _http_value(dev_http, "scope_get_horiz_coord", None)

    assert ip_val == http_val == timeout_reply
    assert ip_val is not None  # a dict, NOT swallowed to None


def test_device_attr_is_int_telescope_id():
    """`.device` MUST be the telescope-id int (never the Seestar object) —
    sun_safety_jog_in_progress(getattr(cli, "device", None)) compares it
    against the monitor's jog telescope-id int. Parity with AlpacaClient."""
    m = InProcessMount(_CannedSeestar({"result": None}), "7")
    assert m.device == 7 and isinstance(m.device, int)
    assert AlpacaClient("h", 5555, "7").device == 7


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------


def test_factory_returns_inprocess_when_registered_and_connected():
    dev = _CannedSeestar({"result": None}, connected=True)
    telescope.seestar_dev[TID] = dev
    client = get_mount_client(TID)
    assert isinstance(client, InProcessMount)
    assert client.device == TID
    client.method_sync("scope_get_horiz_coord")
    assert dev.calls == [{"method": "scope_get_horiz_coord"}]


@pytest.mark.parametrize("host, port", [("remote.example", 5555), ("127.0.0.1", 5556)])
def test_explicit_endpoint_wins_over_same_id_local_device(monkeypatch, host, port):
    from device.config import Config

    monkeypatch.setattr(Config, "port", 5555)
    telescope.seestar_dev[TID] = _CannedSeestar({"result": None}, connected=True)
    client = get_mount_client(TID, host=host, port=port, force_http=False)
    assert isinstance(client, HttpMount)
    assert client.base == f"http://{host}:{port}/api/v1/telescope/{TID}"


def test_factory_falls_back_to_http_when_unregistered():
    # Registry cleared by the fixture.
    client = get_mount_client(TID, port=1234)
    assert isinstance(client, HttpMount)
    assert not isinstance(client, InProcessMount)
    assert client.device == TID
    assert ":1234/" in client.base


def test_factory_http_defaults_port_to_config():
    from device.config import Config

    client = get_mount_client(TID)  # port omitted
    assert isinstance(client, HttpMount)
    assert f":{int(Config.port)}/" in client.base


def test_factory_falls_back_to_http_when_registered_but_not_connected():
    telescope.seestar_dev[TID] = _CannedSeestar({"result": None}, connected=False)
    client = get_mount_client(TID)
    assert isinstance(client, HttpMount)
    assert not isinstance(client, InProcessMount)


def test_factory_force_http_param_bypasses_inprocess():
    telescope.seestar_dev[TID] = _CannedSeestar({"result": None}, connected=True)
    client = get_mount_client(TID, force_http=True)
    assert isinstance(client, HttpMount)
    assert not isinstance(client, InProcessMount)


def test_factory_force_http_config_escape_hatch(monkeypatch):
    telescope.seestar_dev[TID] = _CannedSeestar({"result": None}, connected=True)
    from device.config import Config

    orig = Config.get_toml

    def fake_get_toml(sect, item, default):
        if sect == "mount_client" and item == "force_http":
            return True
        return orig(sect, item, default)

    monkeypatch.setattr(Config, "get_toml", fake_get_toml)
    client = get_mount_client(TID)
    assert isinstance(client, HttpMount)
    assert not isinstance(client, InProcessMount)


# --------------------------------------------------------------------------
# Thread safety
# --------------------------------------------------------------------------


def test_concurrent_method_sync_serialized_by_send_lock():
    dev = _LockingSeestar()
    m = InProcessMount(dev, TID)
    errors: list[tuple[int, int]] = []

    def worker(base: int) -> None:
        for i in range(50):
            seq = base * 1000 + i
            resp = m.method_sync("scope_speed_move", {"seq": seq})
            if resp["result"] != seq:
                errors.append((seq, resp["result"]))

    threads = [threading.Thread(target=worker, args=(b,)) for b in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # No cross-talk: every caller got its own correlated reply back.
    assert errors == []
    # The fake serialized every send — no two sends overlapped.
    assert dev.max_concurrency == 1
    assert dev.calls == 8 * 50


def test_in_process_mount_returns_none_after_mid_session_disconnect():
    """The HTTP action layer refuses a not-connected device on EVERY
    request; a mid-session disconnect must yield the same immediate None
    from InProcessMount instead of pushing into a dead socket."""

    class _FlappingSeestar:
        is_connected = True

        def __init__(self):
            self.calls = []

        def send_message_param_sync(self, payload):
            self.calls.append(payload)
            return {"result": [10.0, 20.0]}

    dev = _FlappingSeestar()
    m = InProcessMount(dev, telescope_id=1)
    assert m.method_sync("scope_get_horiz_coord") == {"result": [10.0, 20.0]}

    dev.is_connected = False
    assert m.method_sync("scope_get_horiz_coord") is None
    assert len(dev.calls) == 1, "disconnected device must not be called"

    dev.is_connected = True
    assert m.method_sync("scope_get_horiz_coord") == {"result": [10.0, 20.0]}


def test_in_process_preemption_reaches_the_socket_writer(monkeypatch):
    from device import sun_safety
    from device.motion_authority import MotionAuthority
    from device.seestar_device import Seestar
    from device.velocity_controller import MotionCommandError, speed_move, stop_motion

    monkeypatch.setattr(sun_safety, "sun_safety_is_locked_out", lambda tid: False)
    monkeypatch.setattr(sun_safety, "sun_safety_jog_in_progress", lambda tid: False)
    writes = []

    class Socket:
        def sendall(self, data):
            writes.append(json.loads(data)["params"]["speed"])

    # Exercise the real final check without a socket or a firmware wait.
    dev = object.__new__(Seestar)
    dev.device_name = "test"
    dev.is_connected = True
    dev.logger = _NullLogger()
    dev._motion = MotionAuthority(TID)
    dev._socket_write_lock = threading.Lock()
    dev._wait_for_reconnect = lambda: True
    dev._verify_gate = False
    dev._rpc_session = None
    dev.s = Socket()

    def send(payload):
        if dev.send_message(json.dumps(payload)):
            return {"result": None}
        return {"error": "refused"}

    dev.send_message_param_sync = send
    owner = InProcessMount(dev, TID)
    speed_move(owner, 100, 45, 5)
    stop_motion(owner)
    speed_move(owner, 200, 45, 5)

    dev._motion.preempt()
    with pytest.raises(MotionCommandError, match="refused"):
        speed_move(owner, 300, 45, 5)
    stop_motion(owner)
    speed_move(InProcessMount(dev, TID), 400, 45, 5)
    assert writes == [100, 0, 200, 0, 400]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({"result": None}, True),
        ({"result": 0, "code": 0}, True),
        ({"error": {"code": 109}}, False),
        ({"result": None, "code": 20}, False),
        ({"result": "Error: Exceeded allotted wait time for result"}, False),
    ],
)
def test_motion_acknowledgements_match_on_both_transports(reply, expected):
    from device.motor_reply import motion_reply_ok

    params = {"speed": 0, "angle": 0, "dur_sec": 1}
    local = InProcessMount(_CannedSeestar(reply), TID)
    assert motion_reply_ok(local.method_sync("scope_speed_move", params)) is expected
    http = _http_value(_CannedSeestar(reply), "scope_speed_move", params)
    assert motion_reply_ok(http) is expected


@pytest.mark.parametrize("via_http", [True, False])
def test_session_excludes_other_writers_and_rejects_delayed_commands(
    via_http, monkeypatch
):
    from device.mount_client import motion_session
    from device.seestar_device import Seestar
    from device import sun_safety

    dev = Seestar(logging.getLogger("session"), "localhost", 4700, "scope", TID, True)
    dev.is_connected = True
    telescope.seestar_dev[TID] = dev
    monkeypatch.setattr(sun_safety, "sun_safety_is_locked_out", lambda tid: False)
    monkeypatch.setattr(dev, "_radec_sun_safe", lambda *_: True)
    monkeypatch.setattr(dev, "_move_scope_sun_safe", lambda *_: True)
    sent = []

    def send(payload):
        assert "motion_session" not in payload
        if dev._motion.allowed("jog", dev._motion.capture()):
            sent.append(payload)
            return {"result": 0}
        return {"error": "refused"}

    monkeypatch.setattr(dev, "send_message_param_sync", send)

    def request(name, params):
        response = _Resp()
        telescope.action().on_put(_Req(name, dict(params)), response, devnum=TID)
        return json.loads(response.text)

    cli = AlpacaClient("localhost", 5555, TID) if via_http else InProcessMount(dev, TID)
    monkeypatch.setattr(cli, "action", request, raising=False)
    jog = {"angle": 0, "speed": 100, "dur_sec": 1}
    with motion_session(cli):
        op = cli._operation
        with pytest.raises(RuntimeError):
            with motion_session(InProcessMount(dev, TID)):
                pytest.fail("competing writer admitted")
        assert dev.start_scheduler({})["code"] != 0
        assert not dev._slew_to_ra_dec([2, 3])
        assert not dev.move_scope(0, 100, 1)
        assert cli.method_sync("scope_speed_move", jog) == {"result": 0}
        dev._motion.preempt()
        assert cli.method_sync("scope_speed_move", jog) is None
    with motion_session(InProcessMount(dev, TID)):
        delayed = request(
            "method_sync",
            {"motion_session": op, "method": "scope_speed_move", "params": jog},
        )
        assert not delayed.get("Value")
        assert not dev._motion.release(op)
    assert sent == [{"method": "scope_speed_move", "params": jog}]


def test_failed_async_send_is_not_reported_as_success():
    from types import SimpleNamespace

    dev = SimpleNamespace(send_message_param=lambda data: -1)
    result = telescope._dispatch_method(
        dev, {"method": "get_device_state"}, asynchronous=True
    )
    assert result["unconfirmed"] and "error" in result


def test_session_timeout_and_late_stops(monkeypatch):
    from device import motion_authority
    from types import SimpleNamespace

    clock = [0]
    monkeypatch.setattr(
        motion_authority, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    guard = motion_authority.MotionAuthority(TID)
    op = guard.claim(remote=True)
    with guard.operation(op):
        old = guard.capture()
        guard.preempt()
        assert guard.allowed("stop", old)
    clock[0] = 61
    next_op = guard.claim()
    assert not guard.allowed("stop", old)
    assert not guard.release(op)
    with pytest.raises(RuntimeError), guard.operation(op):
        pytest.fail("stale worker renewed")
    assert guard.release(next_op)
    guard.note_velocity_write("stop", {"id": 1})
    guard.note_velocity_write("jog", {"id": 2, "params": {"speed": 237, "dur_sec": 5}})
    guard.stopped(1)
    with pytest.raises(RuntimeError):
        guard.claim()
    guard.note_velocity_write("stop", {"id": 3})
    guard.stopped(3)
    assert guard.claim()


def test_remote_release_survives_disconnect():
    from device.motion_authority import MotionAuthority

    dev = _CannedSeestar(None, connected=False)
    dev._motion = MotionAuthority(TID)
    op = dev._motion.claim(remote=True)
    telescope.seestar_dev[TID] = dev
    resp = _Resp()
    telescope.action().on_put(
        _Req("end_motion", {"motion_session": op}), resp, devnum=TID
    )
    assert json.loads(resp.text)["Value"] is True
    assert dev._motion.claim()
