"""Exercise real admission, capture and goto state without a physical scope."""

import logging
import threading

import pytest

from device.seestar_device import Seestar


@pytest.fixture
def scope(monkeypatch):
    device = Seestar(logging.getLogger(__name__), "127.0.0.1", 4700, "Test", 1, True)
    monkeypatch.setattr(device, "_radec_sun_safe", lambda *_args: True)
    monkeypatch.setattr(device, "play_sound", lambda _sound: None)
    monkeypatch.setattr(device, "send_message_param_sync", lambda _: {"result": 0})
    return device


def test_stop_and_create_before_worker_entry(scope, monkeypatch):
    gate = threading.Event()
    entered = threading.Event()
    sent = []
    run = scope._run_schedule

    def delayed(*args):
        entered.set()
        gate.wait(5)
        run(*args)

    monkeypatch.setattr(scope, "_run_schedule", delayed)
    monkeypatch.setattr(scope, "send_message_param_sync", sent.append)
    scope.add_schedule_item({"action": "scope_get_equ_coord"})
    schedule_id = scope.schedule["schedule_id"]
    try:
        assert scope.start_scheduler({})["state"] == "starting"
        assert entered.wait(2)
        assert scope.create_schedule({}) == "scheduler is still active"
        assert scope.stop_scheduler({"schedule_id": schedule_id})["code"] == 0
        assert scope.create_schedule({}) == "scheduler is still active"
    finally:
        gate.set()
        scope.scheduler_thread.join(timeout=2)
    assert not scope.scheduler_thread.is_alive()
    assert sent == []
    assert scope.schedule["state"] == "stopped"
    assert scope.schedule["schedule_id"] == schedule_id
    assert len(scope.schedule["list"]) == 1

    # Cancellation belongs only to the first run.
    scope.start_scheduler({})
    scope.scheduler_thread.join(timeout=2)
    assert sent == [{"method": "scope_get_equ_coord"}]
    assert scope.schedule["state"] == "complete"


@pytest.mark.parametrize(
    "action", ["start_mosaic", "start_spectra", "start_framed_mosaic"]
)
def test_shortcut_requires_ownership_before_replacing_queue(scope, action):
    scope.add_schedule_item({"action": "scope_get_equ_coord"})
    previous = scope.schedule
    scope.event_state["Client"] = {"is_master": False}
    assert getattr(scope, action)({"ra": 1.0, "dec": 2.0})["code"] == -1
    assert scope.schedule is previous
    assert previous["list"][0]["action"] == "scope_get_equ_coord"


def test_bad_shortcut_or_thread_start_failure_preserves_queue(scope, monkeypatch):
    scope.add_schedule_item({"action": "scope_get_equ_coord"})
    previous = scope.schedule
    assert scope.start_mosaic({})["code"] == -1
    assert scope.schedule is previous

    def fail(_thread):
        raise RuntimeError("cannot start worker")

    monkeypatch.setattr(threading.Thread, "start", fail)
    assert scope.start_spectra({"ra": 1.0, "dec": 2.0})["code"] == -1
    assert scope.scheduler_thread is None
    assert scope.schedule is previous
    assert previous["list"][0]["action"] == "scope_get_equ_coord"


def test_worker_failure_releases_admission(scope, monkeypatch):
    def fail():
        raise ValueError("invalid schedule item")

    monkeypatch.setattr(scope, "scheduler_thread_fn", fail)
    scope.start_scheduler({})
    scope.scheduler_thread.join(timeout=2)
    assert scope.schedule["state"] == "stopped"
    assert scope.create_schedule({}) is scope.schedule


_GOTO = {"ra": 1.0, "dec": -20.0, "is_j2000": False}


def test_bad_input_and_firmware_rejection_release_goto(scope, monkeypatch):
    calls = []
    monkeypatch.setattr(
        scope,
        "send_message_param_sync",
        lambda data: calls.append(data) or {"error": "invalid target"},
    )
    assert scope.goto_target({**_GOTO, "ra": "bad", "dec": "bogus"}) is False
    assert scope.goto_target({**_GOTO, "ra": float("nan")}) is False
    assert not calls and not scope.is_goto()
    assert scope.goto_target(_GOTO) is False
    assert not scope.is_goto()
    assert scope.event_state["AutoGoto"]["state"] == "fail"
    assert len(calls) == 1
    monkeypatch.setattr(scope, "send_message_param_sync", lambda _: {"result": 0})
    assert scope.goto_target(_GOTO)


@pytest.mark.parametrize("raw", [False, True])
def test_completion_before_ack_is_preserved(scope, monkeypatch, raw):
    event = "ScopeGoto" if raw else "AutoGoto"

    def accept(_data):
        scope.mark_op_state(event, "complete")
        return {"result": 0}

    monkeypatch.setattr(scope, "send_message_param_sync", accept)
    if raw:
        assert scope._slew_to_ra_dec([1.0, 2.0])
    else:
        assert scope.goto_target(_GOTO)
        assert scope.wait_end_op("goto_target", timeout_s=0)
    assert not scope.is_goto()
    assert scope.event_state[event]["state"] == "complete"


def test_wait_observes_own_generation_after_next_goto(scope):
    assert scope.goto_target(_GOTO)
    scope.mark_op_state("AutoGoto", "complete")
    newer = threading.Thread(target=scope.goto_target, args=(_GOTO,))
    newer.start()
    newer.join(timeout=2)
    assert scope.is_goto()
    assert scope.wait_end_op("goto_target", timeout_s=0)
    assert scope.is_goto()


def test_unknown_reply_reconciles_before_releasing_goto(scope, monkeypatch):
    sent = []

    def timeout(data):
        sent.append(data)
        return {"result": "Error: Exceeded allotted wait time for result"}

    monkeypatch.setattr(scope, "send_message_param_sync", timeout)
    assert not scope.goto_target(_GOTO)
    assert sent[-1] == {"method": "iscope_stop_view", "params": {"stage": "AutoGoto"}}
    assert scope.is_goto()
    assert not scope.goto_target(_GOTO)
    assert len(sent) == 2
    scope.mark_op_state("AutoGoto", "cancel")
    assert not scope.is_goto()


def test_wait_timeout_stops_once_and_allows_recovery(scope, monkeypatch):
    stops = []

    def reply(message):
        if message["method"] == "iscope_stop_view":
            stops.append(1)
        return {"result": 0}

    monkeypatch.setattr(scope, "send_message_param_sync", reply)
    assert scope.goto_target(_GOTO)
    assert not scope.wait_end_op("goto_target", timeout_s=0)
    assert stops == [1]
    assert not scope.is_goto()
    assert scope.goto_target(_GOTO)
    scope.cancel_scheduler()
    assert not scope.wait_end_op("goto_target", timeout_s=0)
    assert stops == [1]
    assert not scope.is_goto()


@pytest.fixture
def capture(scope, monkeypatch):
    scope.schedule.update(state="working", current_item_id="test")
    scope.event_state["scheduler"] = {"cur_scheduler_item": {}}
    commands = []

    def send(message):
        if message["method"] == "iscope_start_stack":
            commands.append("start" if message["params"]["restart"] else "resume")
        elif message.get("params") == {"stage": "Stack"}:
            commands.append("stop")
        return {"result": 0}

    monkeypatch.setattr(scope, "send_message_param_sync", send)
    monkeypatch.setattr(scope, "mosaic_goto_inner_worker", lambda *_a, **_k: True)
    monkeypatch.setattr(scope, "_slew_to_ra_dec", lambda _target: True)
    return commands


@pytest.mark.parametrize("worker", ["mosaic", "framed_mosaic", "spectra"])
def test_skip_actually_stops_each_stack_once(scope, capture, monkeypatch, worker):
    def skip(_seconds):
        assert scope.skip_scheduler_cur_item({})["code"] == 0

    monkeypatch.setattr("device.seestar_device.time.sleep", skip)
    if worker == "mosaic":
        scope.mosaic_thread_fn("T", 1, 2, False, 1, 1, 1, 10, 80, False, "", 1, 5)
    elif worker == "framed_mosaic":
        scope.framed_mosaic_thread_fn("T", 1, 2, False, 1, 1.5, 45, 80, False, 1, 5)
    else:
        scope.spectra_thread_fn(
            {**_GOTO, "target_name": "T", "panel_time_sec": 1, "gain": 80}
        )
    assert capture == ["start", "stop"]
    assert not scope.schedule["is_stacking"]
    assert not scope.is_cur_scheduler_item_working


def test_short_panel_and_active_time_exclude_pause(scope, capture, monkeypatch):
    clock = 0.0
    sleeps = []
    item = scope.event_state["scheduler"]["cur_scheduler_item"]
    monkeypatch.setattr("device.scheduler.monotonic", lambda: clock)

    def advance(seconds):
        nonlocal clock
        sleeps.append(seconds)
        if len(sleeps) == 1:
            clock += 0.25
            scope.pause_scheduler({})
            clock += 60
        elif len(sleeps) == 2:
            assert item["item_remaining_time_s"] == 1
            clock += 60
            assert scope.continue_scheduler({})["code"] == 0
        else:
            clock += seconds

    monkeypatch.setattr("device.seestar_device.time.sleep", advance)
    assert scope._capture_panel({"restart": True}, 1, 1)
    assert clock == 121
    assert sleeps == [1, 0.75, 0.75]
    assert item["item_remaining_time_s"] == 0
    assert capture == ["start", "stop", "resume", "stop"]


def test_scheduler_stop_during_capture_has_single_cleanup(scope, capture, monkeypatch):
    monkeypatch.setattr(
        "device.seestar_device.time.sleep", lambda _: scope.stop_scheduler({})
    )
    assert not scope._capture_panel({"restart": True}, 60, 60)
    assert capture == ["start", "stop"]
    assert not scope.schedule["is_stacking"]


def test_capture_exception_after_start_stops_stack(scope, capture, monkeypatch):
    def fail(_seconds):
        raise RuntimeError("interrupted")

    monkeypatch.setattr("device.seestar_device.time.sleep", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        scope._capture_panel({"restart": True}, 60, 60)
    assert capture == ["start", "stop"]
    assert not scope.schedule["is_stacking"]


def test_raw_timeout_requires_mount_idle_before_recovery(scope, monkeypatch):
    sent = []

    def reply(message):
        sent.append(message["method"])
        if message["method"] == "scope_goto":
            return {"result": "Error: Exceeded allotted wait time for result"}
        if message["method"] == "get_device_state":
            return {"result": {"mount": {"move_type": "goto"}}}
        return {"result": 0}

    monkeypatch.setattr(scope, "send_message_param_sync", reply)
    assert not scope._slew_to_ra_dec([1.0, 2.0])
    assert sent == ["scope_goto", "iscope_stop_view", "get_device_state"]
    assert scope.is_goto()
    scope.mark_op_state("ScopeGoto", "complete")
    assert not scope.is_goto()


def test_abort_invalidates_preflight_and_blocks_admission_until_stop_ack(
    scope, monkeypatch
):
    entered = threading.Event()
    release = threading.Event()

    def reply(message):
        if message["method"] == "iscope_stop_view":
            scope.mark_op_state("AutoGoto", "cancel")
            entered.set()
            release.wait(3)
        return {"result": 0}

    monkeypatch.setattr(scope, "send_message_param_sync", reply)
    epoch = scope._motion.capture()
    assert scope.goto_target(_GOTO)
    stop = threading.Thread(target=scope.stop_slew)
    stop.start()
    try:
        assert entered.wait(2)
        assert scope._motion.capture() != epoch
        assert not scope.goto_target(_GOTO)
    finally:
        release.set()
        stop.join(timeout=2)
    assert scope.goto_target(_GOTO)


@pytest.mark.parametrize("active", [True, False, None])
def test_unconfirmed_stack_start_is_never_replayed(scope, monkeypatch, active):
    calls = []

    def send(msg):
        calls.append(msg["method"])
        if msg["method"] == "get_view_state":
            if active is None:
                return None
            return {
                "result": {
                    "View": {"state": "working" if active else "idle", "stage": "Stack"}
                }
            }
        return {"result": "Error: Exceeded allotted wait time for result"}

    monkeypatch.setattr(scope, "send_message_param_sync", send)
    assert scope.start_stack({"restart": True}) is (active is True)
    assert scope.schedule["is_stacking"] is (active is True)
    assert calls.count("iscope_start_stack") == 1
    assert scope._stack_uncertain is (active is None)


def test_failed_pause_keeps_cleanup_obligation_and_blocks_next_panel(
    scope, capture, monkeypatch
):
    stops = []

    def send(msg):
        if msg["method"] == "iscope_start_stack":
            return {"result": 0}
        if msg["method"] == "iscope_stop_view":
            stops.append(1)
        return None

    def pause(_dt):
        assert scope.pause_scheduler({})["unconfirmed"]
        assert scope.schedule["is_stacking"]
        assert not scope.schedule["is_stacking_paused"]
        scope.skip_scheduler_cur_item({})

    monkeypatch.setattr(scope, "send_message_param_sync", send)
    monkeypatch.setattr("device.seestar_device.time.sleep", pause)
    assert not scope._capture_panel({"restart": True}, 1, 1)
    assert len(stops) == 2
    assert scope.schedule["state"] == "stopped" and scope._stack_uncertain
    assert scope.start_scheduler({})["code"] != 0
    monkeypatch.setattr(scope, "send_message_param_sync", lambda msg: {"result": 0})
    scope.stop_stack()
    assert not scope.schedule["is_stacking"] and not scope._stack_uncertain


def test_force_stop_does_not_release_moving_scope_goto(scope, monkeypatch):
    from device.telescope import _dispatch_method

    def send(msg):
        if msg["method"] == "get_device_state":
            return {"result": {"mount": {"move_type": "goto"}}}
        return {"result": 0}

    monkeypatch.setattr(scope, "send_message_param_sync", send)
    result = _dispatch_method(scope, {"method": "scope_goto", "params": [1, 2]})
    assert result["result"] == 0 and scope.is_goto()
    assert not scope.force_stop_goto()["ok"]
    assert scope.is_goto()
    with pytest.raises(RuntimeError):
        scope.begin_motion()
    scope.mark_op_state("ScopeGoto", "complete")
    assert not scope.wait_end_op("goto_target", timeout_s=0)
    # A late completion cannot undo a failed idle read.
    with pytest.raises(RuntimeError):
        scope.begin_motion()
    monkeypatch.setattr(
        scope,
        "send_message_param_sync",
        lambda msg: {"result": {"mount": {"move_type": "none"}}}
        if msg["method"] == "get_device_state"
        else {"result": 0},
    )
    assert scope.force_stop_goto()["ok"]
    assert scope.begin_motion()
