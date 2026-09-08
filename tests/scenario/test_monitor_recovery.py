"""What the tools must still do when the Monitor is not ticking (design sections 5.2, 5.8, section 4).

The Monitor is the only writer of live/terminal job states, so every way it can stop -- a loop that fell over,
a lease handed to another process, a component someone stopped -- used to freeze the whole ledger: `job_status`
answered `SUBMITTED` for jobs that had finished, `job_control` reported `cancelled` over rows that never moved,
`clusters()` still called the monitor `self`, and a raised `max_pending_per_target` reached new submissions but
not the backlog already held in `QUEUED`. These scenarios drive the registered tools against the in-process fake
cluster with the Monitor deliberately broken, and assert the ledger converges anyway.
"""
from __future__ import annotations

import asyncio
import time

import pytest
from mcp import Client

from scenario.test_e2e_tools import CLUSTER, TARGET, World, call, cluster, spec, submitted_job  # noqa: F401
from slurm_mcp.store import LEASE_NAME


async def sacct_states(c: Client) -> dict[str, str]:
    """Ground truth straight from the cluster: ``{slurm_id: State}``."""
    res = await call(c, "run_command", {"cluster": CLUSTER, "command": "sacct -X -n -o JobID,State"})
    out: dict[str, str] = {}
    for line in res["stdout_tail"].splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = parts[1]
    return out


async def finished_jobs(c: Client, w: World, n: int = 3) -> list[tuple[str, str]]:
    """Submit ``n`` jobs and really run them to completion on the fake cluster."""
    handles = []
    for i in range(n):
        r = await submitted_job(c, w, job=spec(f"done{i}", command="echo hi"))
        handles.append((r["handle"], r["slurm_id"]))
    w.fc.ctl("advance", "--seconds", "60")
    for _, sid in handles:
        w.fc.ctl("run-script", sid)
    w.fc.ctl("advance", "--seconds", "60")
    return handles


def kill_monitor(w: World) -> None:
    """Stop the loops and pretend the last tick is long past (what a dead Monitor looks like to a tool)."""
    for task in w.monitor._tasks.values():
        task.cancel()
    w.monitor.last_tick.clear()


# --- the supervisor ------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_dead_loop_is_restarted_and_reported(cluster, tmp_path):
    """A loop that ends on its own is revived, and the first death is on the record as needs_attention."""
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            assert w.monitor.alive(CLUSTER) and w.monitor.health() is None
            task = w.monitor._tasks[CLUSTER]
            task.cancel()
            await asyncio.sleep(0)
            assert not w.monitor.alive(CLUSTER) and "loop is dead" in (w.monitor.health() or "")

            assert await w.monitor.supervise_once() == [CLUSTER]
            assert w.monitor.alive(CLUSTER) and w.monitor.health() is None
            assert w.monitor.restarts_of_loop[CLUSTER] == 1

            ev = await call(c, "wait_for_events", {"timeout_s": 0, "kinds": ["needs_attention"]})
            whys = [e["payload"].get("why") for e in ev["events"]]
            assert "monitor_stalled" in whys, ev["summary"]

            # a second call with every loop healthy revives nothing and adds no noise
            assert await w.monitor.supervise_once() == []


@pytest.mark.asyncio
async def test_holding_the_lease_without_ticking_restarts_the_monitor(cluster, tmp_path):
    """The lease loop's invariant: we own the lease, therefore the Monitor runs (section 5.2)."""
    async with World(tmp_path, cluster) as w:
        await w.monitor.stop()
        assert not w.monitor.alive() and w.service.lease_token is not None
        await w.service._ensure_monitor_running()
        assert w.monitor.alive(CLUSTER) and w.monitor.health() is None


# --- clusters(): the monitor's health is part of its status --------------------------------------------------

@pytest.mark.asyncio
async def test_clusters_reports_a_stopped_monitor_instead_of_self(cluster, tmp_path):
    """Holding the lease is not ticking: ``monitor: self`` must not paper over a stopped component."""
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            assert (await call(c, "clusters", {}))["clusters"][0]["monitor"] == "self"
            await w.monitor.stop()
            row = (await call(c, "clusters", {}))["clusters"][0]
            assert row["monitor"] == "self (not running)"
            assert any("job states are only as fresh as the last tick" in x for x in row["warnings"])


# --- job_status ----------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_job_status_reconciles_when_the_monitor_is_dead(cluster, tmp_path):
    """The ledger may lag the cluster; it may not lie about it. job_status ticks and revives the Monitor."""
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            handles = await finished_jobs(c, w)
            kill_monitor(w)
            truth = await sacct_states(c)
            assert set(truth.values()) == {"COMPLETED"}, truth

            st = await call(c, "job_status", {"ids": [h for h, _ in handles]})
            assert [j["state"] for j in st["jobs"]] == ["COMPLETED"] * len(handles), st["summary"]
            assert w.monitor.alive(CLUSTER)
            counts = (await call(c, "clusters", {}))["clusters"][0]["tracked_jobs"]
            assert counts == {"queued": 0, "pending": 0, "running": 0}


@pytest.mark.asyncio
async def test_job_status_says_so_when_it_cannot_reconcile(cluster, tmp_path):
    """A lease held by a live foreign process is never stolen -- but the tool must not hide the staleness."""
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            handles = await finished_jobs(c, w, n=1)
            kill_monitor(w)
            # another live slurm-mcp on this host owns the Monitor
            w.store._pid_exists = lambda pid: True
            await w.store.write(lambda conn: w.store.update(
                conn, "lease", {"name": LEASE_NAME}, owner_pid=999999, token=987, renewed_local=w.store._now()))
            await w.service.on_lease_lost()

            st = await call(c, "job_status", {"ids": [h for h, _ in handles]})
            assert st["jobs"][0]["state"] == "SUBMITTED"                 # honestly the last thing we observed
            assert "not reconciled" in st["summary"] and "999999" in st["summary"], st["summary"]
            assert (await call(c, "clusters", {}))["clusters"][0]["monitor"] == "lost to pid 999999"


# --- job_control ---------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_of_a_pending_job_reaches_the_ledger_without_the_monitor(cluster, tmp_path):
    """"accepted" must mean the job is cancelled, not that an scancel was posted to a Monitor that is gone."""
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            handles = []
            for i in range(3):
                r = await submitted_job(c, w, job=spec(f"pend{i}", command="sleep 100000"))
                handles.append((r["handle"], r["slurm_id"]))
            kill_monitor(w)
            assert set((await sacct_states(c)).values()) == {"PENDING"}

            ctl = await call(c, "job_control", {"ids": [h for h, _ in handles], "action": "cancel"})
            assert all(r["accepted"] and r["outcome"] == "cancelled" for r in ctl["results"]), ctl["summary"]
            st = await call(c, "job_status", {"ids": [h for h, _ in handles]})
            assert [j["state"] for j in st["jobs"]] == ["CANCELLED"] * 3, st["summary"]
            assert all(v.startswith("CANCELLED") for v in (await sacct_states(c)).values())
            assert (await call(c, "clusters", {}))["clusters"][0]["tracked_jobs"]["pending"] == 0


@pytest.mark.asyncio
async def test_cancel_of_a_job_that_already_ended_reports_the_truth(cluster, tmp_path):
    """scancel exits 0 for a finished job; the reconcile turns that into ``already_terminal``, not ``cancelled``."""
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            r = await submitted_job(c, w, job=spec("gone", command="echo hi"))
            handle, sid = r["handle"], r["slurm_id"]
            w.fc.ctl("advance", "--seconds", "60")
            w.fc.ctl("run-script", sid)
            w.fc.ctl("advance", "--seconds", "60")
            # The real race: the job ends between the last tick and the cancel, so job_control decides from a
            # row that is fresh by the clock and wrong in fact.
            kill_monitor(w)
            w.monitor.last_tick[CLUSTER] = time.time()

            ctl = await call(c, "job_control", {"ids": [handle], "action": "cancel"})
            outcome = ctl["results"][0]
            assert outcome["outcome"] == "already_terminal" and "COMPLETED" in outcome["message"], ctl["summary"]
            st = await call(c, "job_status", {"ids": [handle]})
            assert st["jobs"][0]["state"] == "COMPLETED"


# --- configure -----------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_raising_the_cap_releases_the_queued_backlog(cluster, tmp_path):
    """A cap only the next submit obeys is not a cap: the jobs already held in QUEUED are re-evaluated too."""
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            await call(c, "configure", {"placement": {"max_pending_per_target": 2}})
            handles = []
            for i in range(4):
                r = await call(c, "submit_job", {"job": spec(f"cap{i}", command="sleep 100"),
                                                 "target": TARGET, "wait_s": 30})
                handles.append(r["handle"])
            st = await call(c, "job_status", {"ids": handles})
            assert [j["state"] for j in st["jobs"]] == ["SUBMITTED", "SUBMITTED", "QUEUED", "QUEUED"], st["summary"]

            kill_monitor(w)                                   # the Monitor dies while the backlog waits
            await call(c, "configure", {"placement": {"max_pending_per_target": 48}})
            for _ in range(40):
                await asyncio.sleep(0.25)
                st = await call(c, "job_status", {"ids": handles})
                if all(j["state"] != "QUEUED" for j in st["jobs"]):
                    break
            assert [j["state"] for j in st["jobs"]] == ["SUBMITTED"] * 4, st["summary"]


# --- the whole picture ---------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_mixed_batch_converges_on_the_cluster_truth(cluster, tmp_path):
    """The reported failure in one test: a batch ends every which way while the Monitor is dead.

    Reported as "sacct says 9 COMPLETED / 10 FAILED / 5 CANCELLED / 1 RUNNING, the ledger says 27 active". The
    ledger may hold more handles than SLURM has ids -- a job held locally in QUEUED never reached sbatch -- but
    no handle whose job has ended may still be counted active, and no count may be a number nobody refreshed.
    """
    async with World(tmp_path, cluster) as w:
        async with Client(w.server) as c:
            await call(c, "configure", {"placement": {"max_pending_per_target": 20}})
            done, failed, killed, running = [], [], [], []
            for bucket, n, command in ((done, 3, "echo ok"), (failed, 3, "exit 7"),
                                       (killed, 2, "sleep 100000"), (running, 1, "sleep 100000")):
                for i in range(n):
                    r = await submitted_job(c, w, job=spec(f"mix{len(bucket)}{i}", command=command))
                    bucket.append((r["handle"], r["slurm_id"]))
            # one more job than the target's cap allows: held locally, never an sbatch, no slurm_id
            await call(c, "configure", {"placement": {"max_pending_per_target": 9}})
            held = await call(c, "submit_job", {"job": spec("held", command="echo ok"), "target": TARGET,
                                                "wait_s": 30})
            assert held["state"] == "QUEUED" and not held["slurm_id"], held["summary"]

            w.fc.ctl("advance", "--seconds", "60")
            for _, sid in done + failed:
                w.fc.ctl("run-script", sid)
            for _, sid in killed:                       # cancelled outside the server, as a user would
                await call(c, "run_command", {"cluster": CLUSTER, "command": f"scancel {sid}"})
            w.fc.ctl("advance", "--seconds", "60")

            kill_monitor(w)                             # ... and only now does anything ask the server
            truth = await sacct_states(c)
            # sacct spells an scancel of a pending job "CANCELLED by <uid>"
            assert sorted(v.split()[0].rstrip("+") for v in truth.values()) ==                 ["CANCELLED"] * 2 + ["COMPLETED"] * 3 + ["FAILED"] * 3 + ["RUNNING"]

            everything = [h for h, _ in done + failed + killed + running] + [held["handle"]]
            st = await call(c, "job_status", {"ids": everything})
            states = {j["handle"]: j["state"] for j in st["jobs"]}
            assert [states[h] for h, _ in done] == ["COMPLETED"] * 3, st["summary"]
            assert [states[h] for h, _ in failed] == ["FAILED"] * 3, st["summary"]
            assert [states[h] for h, _ in killed] == ["CANCELLED"] * 2, st["summary"]
            assert [states[h] for h, _ in running] == ["RUNNING"], st["summary"]

            # Exactly the two jobs that have not ended are active: the running one and the held one -- which the
            # same reconcile released, since finishing 8 jobs freed the slots it was waiting for.
            counts = (await call(c, "clusters", {}))["clusters"][0]["tracked_jobs"]
            assert counts["running"] == 1 and counts["queued"] + counts["pending"] == 1, counts
            active = await call(c, "list_jobs", {"state": "active"})
            assert {j["handle"] for j in active["jobs"]} == {running[0][0], held["handle"]}, active["summary"]
