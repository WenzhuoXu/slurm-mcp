"""``collect_results`` and the in-flight guard (design section 5.5, measured on a real machine 2026-09-12).

``download`` skips files modified in the last ``IN_PROGRESS_S`` seconds because they may still be being written.
A job on a machine with no scheduler can start and finish inside one tool call, so *every* output it declares is
that young when ``collect_results`` runs, and the guard turned the whole collect into "0 files" with no reason
given. A terminal job writes nothing more, so the collect waits the window out once and tries again.

The download layer is stubbed here: what is under test is the decision in ``collect``, not SFTP.
"""
from __future__ import annotations

from typing import Any

import pytest

from slurm_mcp.events import EventBus
from slurm_mcp.models import TransferResult, TransferState
from slurm_mcp.store import Store
from slurm_mcp.transfer import IN_PROGRESS_S, TERMINAL_STATE_NAMES, TransferManager

SPEC = {"name": "j", "command": "true", "resources": {"time": "00:05:00"}, "outputs": ["made.txt"]}


class _Service:
    """The slice of Service that ``collect`` touches."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.events = EventBus(store, session_id="t")
        self.components: dict[str, Any] = {}

    def profile(self, cluster: str) -> Any:
        return type("P", (), {"remote_root": "/home/me/work", "name": cluster})()

    def client(self, cluster: str) -> Any:
        return None

    async def caps(self, cluster: str, refresh: bool = False) -> dict[str, Any]:
        return {"home": "/home/me", "remote_root": "/home/me/work", "remote_now": 1_000_000}


def _job(store: Store, state: str) -> str:
    def fn(conn: Any) -> str:
        handle = store.next_handle(conn, "job")
        store.insert_job(conn, handle=handle, kind="job", name="j", state=state, spec_json=SPEC,
                         placement_mode="explicit", attempt_no=1)
        store.insert_attempt(conn, handle=handle, attempt_no=1, cluster="drc", token="t-1",
                             ctrl_root="/home/me/.slurm-mcp/jobs/j1", ctrl_dir="/home/me/.slurm-mcp/jobs/j1/a1",
                             workdir="/home/me/work/j", state="ACTIVE", cause="initial",
                             target_json={"cluster": "drc", "partitions": ["local"]},
                             stdout_path="/home/me/.slurm-mcp/jobs/j1/out/slurm.out")
        return handle
    return store.write_sync(fn)


def _manager(store: Store, *, in_progress_first: bool) -> tuple[TransferManager, list[dict[str, Any]]]:
    """A manager whose ``download`` reports in-flight files on the first call to each glob group, then files."""
    tm = TransferManager(_Service(store))
    calls: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()

    async def fake_download(cluster: str, globs: Any, local_dir: str, **kw: Any) -> TransferResult:
        key = tuple(globs)
        first = key not in seen
        seen.add(key)
        calls.append({"globs": list(globs), "rel_base": kw.get("rel_base"), "first": first})
        if first and in_progress_first:
            return TransferResult(summary=f"nothing fetched: 1 file(s) were modified in the last {IN_PROGRESS_S}s",
                                  state=TransferState.done, skipped_in_progress=list(globs))
        return TransferResult(summary="download: 1 file(s)", state=TransferState.done, files_sent=1, bytes=7,
                              transfer_id="t1")
    tm.download = fake_download                                     # type: ignore[method-assign]
    return tm, calls


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "state.db", pid=1, host="h", pid_exists=lambda pid: True)
    yield s
    s.close()


@pytest.mark.asyncio
async def test_a_terminal_jobs_fresh_outputs_are_retried_not_abandoned(store, monkeypatch):
    monkeypatch.setattr("slurm_mcp.transfer.IN_PROGRESS_S", 0)      # do not really sleep 15 s in a unit test
    handle = _job(store, "COMPLETED")
    tm, calls = _manager(store, in_progress_first=True)
    rows = await tm.collect([handle], local_dir=str(store.path.parent / "out"), wait_s=30)
    first_pass = [c for c in calls if c["first"]]
    retried = [c for c in calls if not c["first"]]
    # every group that reported in-flight files is tried exactly once more, and those files are what came back
    assert len(retried) == len(first_pass), calls
    assert rows[0]["files"] == len(retried), rows
    assert rows[0].get("note") is None
    assert any("made.txt" in g for c in retried for g in c["globs"])


@pytest.mark.asyncio
async def test_a_live_job_keeps_the_guard_and_says_what_it_left_behind(store, monkeypatch):
    monkeypatch.setattr("slurm_mcp.transfer.IN_PROGRESS_S", 0)
    handle = _job(store, "RUNNING")                                 # still writing: the guard must hold
    tm, calls = _manager(store, in_progress_first=True)
    rows = await tm.collect([handle], local_dir=str(store.path.parent / "out2"), wait_s=30)
    assert rows[0]["files"] == 0, rows
    assert "still being written" in (rows[0].get("note") or ""), rows[0]
    assert all(c["first"] for c in calls), "a running job must not be retried into"


@pytest.mark.asyncio
async def test_nothing_in_flight_means_no_second_pass(store):
    handle = _job(store, "COMPLETED")
    tm, calls = _manager(store, in_progress_first=False)
    rows = await tm.collect([handle], local_dir=str(store.path.parent / "out3"), wait_s=30)
    assert rows[0]["files"] == len(calls) and rows[0].get("note") is None
    assert all(c["first"] for c in calls), calls


def test_terminal_state_names_cover_every_way_a_job_can_end():
    from slurm_mcp.slurm.states import TERMINAL
    assert {s.value for s in TERMINAL} <= set(TERMINAL_STATE_NAMES)
