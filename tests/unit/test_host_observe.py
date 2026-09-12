"""Unit tests for :func:`slurm_mcp.monitor.observe_host` (design section 14.5): the pure state machine.

The same contract the SLURM table is tested against in tests/scenario/test_monitor_recovery.py, for a machine:
one evidence set in, one :class:`Outcome` out, events emitted once per transition, and applying an outcome twice
changes nothing. The evidence is ``status.json`` + the heartbeat + whether the pid is alive.
"""
from __future__ import annotations

import json
from typing import Any

from slurm_mcp.monitor import HOST_STALE_TICKS_LOST, observe_host
from slurm_mcp.slurm.states import AttemptState, JobState

NOW = 1_757_694_600
CTRL = "/home/wxu/work/.slurm-mcp/jobs/j1/a1"


def job(**kw: Any) -> dict[str, Any]:
    row = {"handle": "j1", "kind": "job", "cluster": "drc", "slurm_id": "4242", "state": JobState.RUNNING.value,
           "start_ts": NOW - 100, "stale_ticks": 0, "attempt_no": 1, "restarts": 0,
           "spec_json": json.dumps({"name": "j", "command": "x", "resources": {"time": "01:00:00", "gpus": 1}}),
           "ctrl_dir": CTRL, "stdout_path": f"{CTRL}/stdout"}
    row.update(kw)
    return row


def status(phase: str, **kw: Any) -> dict[str, Any]:
    out = {"v": 2, "phase": phase, "rc": None, "cause": "", "restart": 0, "job_id": "", "node": "drc",
           "start": NOW - 100, "now": NOW, "pid": 4242, "signal": "", "forwarded": "", "limit_s": 3600,
           "grace_s": 120}
    out.update(kw)
    return out


def files(phase: str | None = None, *, heartbeat: int | None = None, pid: str | None = "4242",
          **status_kw: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    if phase is not None:
        entry["status.json"] = status(phase, **status_kw)
    if heartbeat is not None:
        entry["heartbeat"] = str(heartbeat)
    if pid is not None:
        entry["pid"] = pid
    return entry


def kinds(out: Any) -> list[str]:
    return [k for k, _summary, _payload in out.events]


def payload(out: Any, kind: str) -> dict[str, Any]:
    return next(p for k, _s, p in out.events if k == kind)


# -- running ----------------------------------------------------------------------------------------

def test_a_running_wrapper_keeps_the_job_running_and_records_the_heartbeat():
    out = observe_host(job(), files("running", heartbeat=NOW - 5), True, NOW)
    assert out.job.get("state") is None                 # already RUNNING: no transition, no event
    assert out.job["heartbeat_ts"] == NOW - 5 and out.job["last_seen_ts"] == NOW
    assert kinds(out) == []


def test_the_first_sighting_of_a_wrapper_emits_started():
    out = observe_host(job(state=JobState.SUBMITTING.value, start_ts=None), files("running"), True, NOW)
    assert out.job["state"] == JobState.RUNNING.value
    assert kinds(out) == ["started"]
    assert payload(out, "started")["node"] == "drc" and payload(out, "started")["wait_s"] == 0


def test_a_stale_heartbeat_is_reported_once():
    row = job()
    out = observe_host(row, files("running", heartbeat=NOW - 1000), True, NOW)
    assert "needs_attention" in kinds(out)
    assert payload(out, "needs_attention")["why"] == "heartbeat_stale"
    again = observe_host(row, files("running", heartbeat=NOW - 1000), True, NOW,
                         prior_kinds={"needs_attention:heartbeat_stale"})
    assert "needs_attention" not in kinds(again)


def test_progress_json_is_carried_into_the_ledger():
    entry = files("running")
    entry["progress.json"] = {"step": 120, "loss": 0.4}
    out = observe_host(job(), entry, True, NOW)
    assert out.job["progress_json"] == {"step": 120, "loss": 0.4}


# -- finishing --------------------------------------------------------------------------------------

def test_rc_zero_is_completed():
    out = observe_host(job(), files("exited", rc=0), False, NOW)
    assert out.terminal == JobState.COMPLETED and out.job["state"] == JobState.COMPLETED.value
    assert out.job["exit_code"] == 0 and out.job["terminal_ts"] == NOW
    assert out.attempt["state"] == AttemptState.DONE.value and out.attempt["final_state"] == "COMPLETED"
    assert kinds(out) == ["completed"]
    p = payload(out, "completed")
    assert p["source"] == "helper" and p["elapsed_s"] == 100 and p["pid"] == 4242 and p["scheduler"] == "none"


def test_a_nonzero_rc_is_failed_with_the_code():
    out = observe_host(job(), files("exited", rc=17), False, NOW)
    assert out.terminal == JobState.FAILED and out.job["exit_code"] == 17
    assert payload(out, "failed")["exit_code"] == 17


def test_the_time_limit_is_a_timeout_not_a_failure():
    """run.sh sends USR1 then TERM at the limit, so wrap.sh classifies it exactly as on a cluster."""
    out = observe_host(job(), files("exited", rc=143, cause="timeout", signal="TERM", forwarded="TERM"),
                       False, NOW)
    assert out.terminal == JobState.TIMEOUT
    assert payload(out, "timeout")["cause"] == "timeout" and payload(out, "timeout")["exit_signal"] == 15


def test_a_cancel_is_cancelled_and_says_who_asked():
    out = observe_host(job(cancel_requested_ts=NOW - 10), files("exited", rc=143, cause="cancel"), False, NOW)
    assert out.terminal == JobState.CANCELLED and payload(out, "cancelled")["by"] == "agent"


def test_every_terminal_state_releases_the_devices():
    for rc, cause in ((0, ""), (1, ""), (143, "timeout"), (143, "cancel")):
        out = observe_host(job(cancel_requested_ts=NOW if cause == "cancel" else None),
                           files("exited", rc=rc, cause=cause), False, NOW)
        assert {a["op"] for a in out.actions} >= {"release_devices"}, (rc, cause)


def test_applying_the_same_terminal_observation_twice_emits_nothing_the_second_time():
    first = observe_host(job(), files("exited", rc=0), False, NOW)
    settled = job(state=JobState.COMPLETED.value, exit_code=0, terminal_ts=NOW, end_ts=NOW)
    second = observe_host(settled, files("exited", rc=0), False, NOW)
    assert kinds(first) == ["completed"] and kinds(second) == []
    assert second.terminal is None


# -- the pid is gone --------------------------------------------------------------------------------

def test_a_vanished_pid_takes_two_ticks_and_then_is_lost():
    row = job()
    first = observe_host(row, files("running"), False, NOW)
    assert first.job["stale_ticks"] == 1 and first.terminal is None and kinds(first) == []
    row = job(stale_ticks=first.job["stale_ticks"])
    second = observe_host(row, files("running"), False, NOW + 60)
    assert HOST_STALE_TICKS_LOST == 2
    assert second.terminal == JobState.LOST
    assert "lost" in kinds(second) and "needs_attention" in kinds(second)
    assert payload(second, "needs_attention")["why"] == "vanished"


def test_a_vanished_pid_after_a_cancel_is_cancelled_not_lost():
    row = job(stale_ticks=1, cancel_requested_ts=NOW - 5)
    out = observe_host(row, files("running"), False, NOW)
    assert out.terminal == JobState.CANCELLED and payload(out, "cancelled")["cause"] == "cancel"


def test_liveness_beats_a_stale_status_file():
    """A SIGKILLed wrapper leaves status.json saying "running" for ever; the pid decides (section 14.5)."""
    out = observe_host(job(stale_ticks=1), files("running", heartbeat=NOW - 2), False, NOW)
    assert out.terminal == JobState.LOST


def test_an_exit_status_beats_a_dead_pid():
    """The wrapper writes status.json and then exits, so "gone" with an exit status is a normal finish."""
    out = observe_host(job(), files("exited", rc=0), False, NOW)
    assert out.terminal == JobState.COMPLETED


def test_an_unprobed_pid_changes_nothing():
    out = observe_host(job(slurm_id=None, state=JobState.SUBMITTING.value), files(None, pid=None), None, NOW)
    assert out.job == {} and out.events == []


# -- allocations ------------------------------------------------------------------------------------

def test_an_agent_that_is_ready_makes_the_allocation_ready_once():
    row = job(kind="alloc", handle="a3", state=JobState.SUBMITTING.value, alloc_ready=0)
    out = observe_host(row, files("ready"), True, NOW)
    assert out.job["state"] == JobState.RUNNING.value and out.job["alloc_ready"] == 1
    assert kinds(out) == ["started", "alloc_ready"]
    ready = job(kind="alloc", handle="a3", alloc_ready=1)
    assert "alloc_ready" not in kinds(observe_host(ready, files("running"), True, NOW))


def test_an_allocation_nearing_its_end_warns_once():
    row = job(kind="alloc", handle="a3", alloc_ready=1, alloc_end_ts=NOW + 300)
    out = observe_host(row, files("running"), True, NOW)
    assert "alloc_expiring" in kinds(out)
    assert payload(out, "alloc_expiring")["minutes_left"] == 5
    assert "alloc_expiring" not in kinds(observe_host(row, files("running"), True, NOW,
                                                      prior_kinds={"alloc_expiring"}))


def test_an_agent_exiting_cleanly_ends_the_allocation_and_aborts_its_commands():
    row = job(kind="alloc", handle="a3", alloc_ready=1)
    out = observe_host(row, files("exited", rc=0), False, NOW)
    assert out.terminal == JobState.COMPLETED
    assert kinds(out) == ["completed", "alloc_ended"]
    assert {a["op"] for a in out.actions} == {"release_devices", "abort_cmds"}


def test_an_agent_killed_by_a_signal_is_still_the_end_of_the_allocation():
    row = job(kind="alloc", handle="a3", alloc_ready=1)
    out = observe_host(row, files("exited", rc=143, cause="cancel"), False, NOW)
    assert out.terminal == JobState.CANCELLED and "alloc_ended" in kinds(out)
