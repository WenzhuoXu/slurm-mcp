"""End-to-end scenarios on a machine with no scheduler (design section 14), through the registered MCP tools.

Everything here runs against ``tests/sshd_harness.fake_host``: a real in-process SSH server, real Git Bash, real
files over SFTP, the real helper bundle, and a stub ``nvidia-smi`` whose state the test edits to make a device
busy or take the driver away. Nothing about SLURM is on that PATH, which is the point -- these tests fail if any
code path reaches for ``sbatch``, ``squeue`` or ``sacct``.

Covered: discovery of a machine (14.2); ``clusters``/``cluster_status`` reporting devices and their owners (14.3);
submit -> launch -> RUNNING -> COMPLETED with ``wrap.sh``'s ``status.json`` and the events a cluster job emits
(14.4, 14.5); ``CUDA_VISIBLE_DEVICES`` pinned to the device that was actually free (14.7); a job held QUEUED
because someone else holds the GPUs, then started by a later tick when they free up (14.7); a failing payload
reported FAILED with its exit code; cancel; an allocation holding a device with ``alloc_run`` commands on it
(14.6); and the refusals -- ``plan_job`` and ``job_control(hold)`` naming what to use instead (14.8).
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from mcp import Client

from slurm_mcp.alloc import AllocManager
from slurm_mcp.config import ClusterProfile
from slurm_mcp.events import EventBus
from slurm_mcp.host.runner import HostRunner
from slurm_mcp.monitor import Monitor
from slurm_mcp.server import build_server
from slurm_mcp.service import ClusterRegistry, Service
from slurm_mcp.store import Store
from slurm_mcp.submitter import Submitter
import fakehost
from sshd_harness import SSH_PASSWORD, SSH_USER, fake_host

HOST = "drc"
WRAP_BANNER = "=== slurm-mcp wrap:"


@pytest_asyncio.fixture
async def machine():
    async with fake_host(HOST, gpus=4) as fh:
        yield fh


def profile_for(fh: Any, name: str = HOST, **kw: Any) -> ClusterProfile:
    os.environ["SLURM_MCP_PASSWORD_" + name.upper().replace("-", "_")] = SSH_PASSWORD
    kw.setdefault("remote_root", fh.env["HOME"] + "/work")
    return ClusterProfile(name=name, host=fh.host, user=SSH_USER, port=fh.port, auth="password",
                          scheduler="none", **kw)


class World:
    """A ``Service`` with the components the lifespan attaches, and the MCP server built on it."""

    def __init__(self, tmp_path: Path, fh: Any, *, profile: ClusterProfile | None = None,
                 session_id: str = "hsess") -> None:
        self.fh = fh
        self.store = Store(Path(tmp_path) / "state.db")
        self.events = EventBus(self.store, session_id=session_id)
        self.registry = ClusterRegistry({HOST: profile or profile_for(fh)}, self.store)
        self.service = Service(self.store, self.events, self.registry, session_id)
        self.server: Any = None

    async def __aenter__(self) -> "World":
        info = await self.service.acquire_lease()
        assert info.acquired, info.reason
        self.service.attach("submitter", Submitter(self.service))
        self.service.attach("monitor", Monitor(self.service))
        self.service.attach("alloc", AllocManager(self.service))
        self.service.attach("host", HostRunner(self.service))
        await self.service.start()
        self.server = build_server(self.service)
        return self

    async def __aexit__(self, *exc: object) -> None:
        try:
            await self.service.stop()
            await self.service.release_lease()
        finally:
            await self.registry.close()
            self.store.close()

    @property
    def monitor(self) -> Monitor:
        return self.service.components["monitor"]

    async def tick(self) -> Any:
        report = await self.monitor.tick_now(HOST)
        assert report.ok or report.skipped, report.error
        return report

    async def tick_until(self, handle: str, states: tuple[str, ...], *, rounds: int = 40) -> dict[str, Any]:
        """Tick until the handle reaches one of ``states`` (the payload runs in real time here)."""
        for _ in range(rounds):
            await self.tick()
            row = await self.store.read(lambda c: self.store.get_job(c, handle))
            if row and str(row.get("state")) in states:
                return row
            await asyncio.sleep(0.4)
        row = await self.store.read(lambda c: self.store.get_job(c, handle))
        raise AssertionError(f"{handle} never reached {states}: {row and row.get('state')} ({row})")


def spec(name: str = "hostjob", *, command: str = "echo payload-ran", time_: str = "00:10:00",
         gpus: int = 1, **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"name": name, "command": command, "resources": {"time": time_, "gpus": gpus}}
    body.update(kw)
    return body


async def call(client: Client, name: str, args: dict[str, Any]) -> dict[str, Any]:
    r = await client.call_tool(name, args)
    assert not r.is_error, (name, [getattr(c, "text", c) for c in r.content])
    data = r.structured_content
    assert isinstance(data, dict) and data.get("summary"), (name, data)
    assert isinstance(data.get("unread_events"), int), (name, data)
    return data


async def call_err(client: Client, name: str, args: dict[str, Any]) -> str:
    """A tool that must fail: the ToolError text of design section 9.1 comes back in ``content``."""
    r = await client.call_tool(name, args)
    assert r.is_error, (name, r.structured_content)
    return " ".join(getattr(c, "text", "") for c in r.content)


# -- discovery and status ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_discovery_reports_a_machine_not_a_cluster(machine, tmp_path):
    async with World(tmp_path, machine) as w:
        caps = await w.service.caps(HOST)
        assert caps["scheduler"] == "none"
        assert caps["partitions"] == {} and caps["su_balance"] is None and caps["slurm_version"] is None
        assert caps["gpu_count"] == 4 and caps["driver_version"] == "550.127.05"
        assert [g["index"] for g in caps["gpus"]] == [0, 1, 2, 3]
        assert caps["gpus"][0]["name"] == "NVIDIA RTX 4000 Ada Generation"
        assert caps["gpus"][0]["mem_total_mb"] == 20475
        assert caps["home"] == machine.env["HOME"] and caps["user"] == SSH_USER
        assert caps["cpu"]["count"] and caps["mem"]["total_kb"] and "load_1" in caps["load"]
        assert caps["cmd_timeout_s"] == 120 and caps["control_root"].endswith("/.slurm-mcp")
        assert caps["tools"]["nvidia-smi"] is True and caps["tools"]["bash"] is True


@pytest.mark.asyncio
async def test_clusters_and_cluster_status_show_devices(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        rows = await call(c, "clusters", {"refresh": True})
        row = next(r for r in rows["clusters"] if r["name"] == HOST)
        assert row["scheduler"] == "none" and row["gpus_total"] == 4 and row["gpus_free"] == 4
        assert "4/4 GPUs free" in rows["summary"]

        machine.busy_gpu(1, user="chaneuis")
        st = await call(c, "cluster_status", {"cluster": HOST, "detail": "gpus", "refresh": True})
        assert st["scheduler"] == "none" and st["partitions"] == []
        by_index = {g["index"]: g for g in st["gpus"]}
        assert by_index[0]["free"] is True and by_index[1]["free"] is False
        assert "in use by" in by_index[1]["why_busy"]
        assert by_index[1]["processes"] and by_index[1]["processes"][0]["pid"] == 318244
        assert st["machine"]["gpus_free"] == 3 and st["machine"]["gpus_total"] == 4
        assert st["machine"]["cpu_count"] and st["machine"]["mem_total_gb"]
        assert "3 free" in st["summary"]


@pytest.mark.asyncio
async def test_status_survives_a_machine_with_no_driver(machine, tmp_path):
    """A box with no NVIDIA driver is a CPU machine, not an error (design section 14.2)."""
    machine.set_gpu_state(gpus=[], apps=[])
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        st = await call(c, "cluster_status", {"cluster": HOST, "refresh": True})
        assert st["gpus"] == [] and st["machine"]["gpus_total"] == 0
        assert "no GPUs" in st["summary"]
        r = await call(c, "submit_job", {"job": spec(gpus=0, command="echo cpu-only"), "wait_s": 30})
        assert r["state"] == "RUNNING" and r["slurm_id"]
        row = await w.tick_until(r["handle"], ("COMPLETED",))
        assert row["exit_code"] == 0


# -- the submit -> run -> finish loop ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_submit_runs_wrapped_payload_and_reports_completed(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        r = await call(c, "submit_job", {"job": spec(command="echo payload-ran; nvidia-smi -L || true"),
                                         "wait_s": 30})
        assert r["kind"] == "job" and r["cluster"] == HOST
        # a machine has no queue: the job is RUNNING the moment the launcher answers, with a pid as its id
        assert r["state"] == "RUNNING", r["summary"]
        assert r["slurm_id"] and int(r["slurm_id"]) > 0
        assert r["target"] == f"{HOST}:local"
        handle = r["handle"]

        row = await w.tick_until(handle, ("COMPLETED", "FAILED"))
        assert str(row["state"]) == "COMPLETED" and row["exit_code"] == 0

        logs = await call(c, "job_logs", {"id": handle})
        text = logs["out"]["text"]
        assert "payload-ran" in text and WRAP_BANNER in text

        status = await call(c, "job_status", {"ids": [handle]})
        job = status["jobs"][0]
        assert job["state"] == "COMPLETED" and job["exit"]["rc"] == 0
        assert job["paths"]["stdout"] and job["paths"]["ctrl_dir"]

        events = await call(c, "wait_for_events", {"timeout_s": 0})
        kinds = [e["kind"] for e in events["events"]]
        assert kinds[:2] == ["submitted", "started"] and "completed" in kinds
        submitted = next(e for e in events["events"] if e["kind"] == "submitted")
        assert submitted["payload"]["scheduler"] == "none" and submitted["payload"]["pid"] == int(r["slurm_id"])


@pytest.mark.asyncio
async def test_collect_results_pulls_outputs_back_from_a_machine(machine, tmp_path):
    """Requirement 6 on a machine: the same spec.outputs globs, the same incremental download."""
    local = tmp_path / "results"
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        job = spec(command="echo metric=0.42 > metrics.txt; echo done", gpus=0,
                   outputs=["metrics.txt"])
        r = await call(c, "submit_job", {"job": job, "wait_s": 30})
        await w.tick_until(r["handle"], ("COMPLETED",))
        out = await call(c, "collect_results", {"ids": [r["handle"]], "local_dir": str(local)})
        assert out["jobs"][0]["files"] >= 1, out["summary"]
        files = {p.name: p.read_text(encoding="utf-8").strip() for p in local.rglob("metrics.txt")}
        assert files and list(files.values())[0] == "metric=0.42"


@pytest.mark.asyncio
async def test_asking_for_more_gpus_than_the_machine_has_fails_instead_of_waiting(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        await call(c, "clusters", {"refresh": True})
        text = await call_err(c, "submit_job", {"job": spec(gpus=8), "wait_s": 20})
        assert "E_NO_GPU_FREE" in text and "cannot ever give 8" in text


@pytest.mark.asyncio
async def test_max_gpus_caps_what_slurm_mcp_will_hold(machine, tmp_path):
    """The etiquette cap on a shared box: two devices for us, whatever the machine has (section 14.7)."""
    profile = profile_for(machine, max_gpus=2)
    async with World(tmp_path, machine, profile=profile) as w, Client(w.server) as c:
        await call(c, "clusters", {"refresh": True})
        first = await call(c, "allocate", {"cluster": HOST, "resources": {"time": "00:10:00", "gpus": 2},
                                          "hours": 0.2, "wait_s": 30})
        assert first["state"] == "RUNNING"
        assert sorted((await w.service.device_claims(HOST))[first["handle"]]) == [0, 1]
        second = await call(c, "submit_job", {"job": spec(command="echo second", gpus=1), "wait_s": 20})
        assert second["state"] == "QUEUED", second["summary"]
        events = await call(c, "wait_for_events", {"timeout_s": 0})
        why = next(e for e in events["events"] if e["kind"] == "queued")["payload"]["why"]
        assert "max_gpus=2" in why
        await call(c, "job_control", {"ids": [first["handle"], second["handle"]], "action": "cancel"})


@pytest.mark.asyncio
async def test_cuda_visible_devices_is_pinned_to_a_free_device(machine, tmp_path):
    """The device the job gets is one nobody else was using, and the payload can see only that one."""
    machine.busy_gpu(0, user="chaneuis")
    machine.busy_gpu(1, user="chaneuis", pid=318245)
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        await call(c, "clusters", {"refresh": True})
        r = await call(c, "submit_job", {"job": spec(command='echo "CVD=$CUDA_VISIBLE_DEVICES"'), "wait_s": 30})
        handle = r["handle"]
        await w.tick_until(handle, ("COMPLETED",))
        logs = await call(c, "job_logs", {"id": handle})
        assert "CVD=2" in logs["out"]["text"]       # 0 and 1 are someone else's, 2 is the emptiest free one
        claims = await w.service.device_claims(HOST)
        assert claims == {}                                # a finished job holds nothing
        st = await call(c, "cluster_status", {"cluster": HOST, "detail": "gpus"})
        assert {g["index"] for g in st["gpus"] if not g["free"]} == {0, 1}


@pytest.mark.asyncio
async def test_job_waits_in_the_ledger_until_a_device_frees_up(machine, tmp_path):
    """No queue exists on a machine, so slurm-mcp holds the job itself and starts it on a later tick (14.7)."""
    for index in range(4):
        machine.busy_gpu(index, pid=400000 + index)
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        await call(c, "clusters", {"refresh": True})
        r = await call(c, "submit_job", {"job": spec(command="echo finally-ran"), "wait_s": 20})
        assert r["state"] == "QUEUED", r["summary"]
        handle = r["handle"]
        events = await call(c, "wait_for_events", {"timeout_s": 0})
        queued = next(e for e in events["events"] if e["kind"] == "queued")
        assert "waiting for 1 GPU" in queued["payload"]["why"]
        assert "in use by" in queued["payload"]["why"]

        await w.tick()
        row = await w.store.read(lambda conn: w.store.get_job(conn, handle))
        assert str(row["state"]) == "QUEUED"               # still nothing free

        machine.set_gpu_state(apps=[], gpus=[{**g, "mem_used": 10, "util": 0}
                                             for g in machine.gpu_state()["gpus"]])
        row = await w.tick_until(handle, ("COMPLETED",))
        assert row["exit_code"] == 0
        logs = await call(c, "job_logs", {"id": handle})
        assert "finally-ran" in logs["out"]["text"]


@pytest.mark.asyncio
async def test_failing_payload_is_reported_with_its_exit_code(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        r = await call(c, "submit_job", {"job": spec(command="echo about-to-fail; exit 17"), "wait_s": 30})
        row = await w.tick_until(r["handle"], ("FAILED", "COMPLETED"))
        assert str(row["state"]) == "FAILED" and row["exit_code"] == 17
        events = await call(c, "wait_for_events", {"timeout_s": 0})
        failed = next(e for e in events["events"] if e["kind"] == "failed")
        assert failed["payload"]["exit_code"] == 17 and failed["payload"]["source"] == "helper"


@pytest.mark.asyncio
async def test_cancel_stops_a_running_job_and_frees_the_device(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        r = await call(c, "submit_job", {"job": spec(command="sleep 300", time_="01:00:00", grace_s=1),
                                         "wait_s": 30})
        handle = r["handle"]
        await w.tick()
        claims = await w.service.device_claims(HOST)
        assert claims.get(handle) == [0]
        out = await call(c, "job_control", {"ids": [handle], "action": "cancel"})
        assert out["results"][0]["accepted"] is True
        row = await w.tick_until(handle, ("CANCELLED", "FAILED", "COMPLETED"))
        assert str(row["state"]) == "CANCELLED", row
        assert (await w.service.device_claims(HOST)).get(handle) is None


# -- allocations ------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_allocation_holds_a_device_and_runs_commands_on_it(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        a = await call(c, "allocate", {"cluster": HOST, "resources": {"time": "00:10:00", "gpus": 1},
                                       "hours": 0.5, "wait_s": 30})
        alloc = a["handle"]
        assert a["state"] == "RUNNING", a["summary"]       # nothing to queue for
        claims = await w.service.device_claims(HOST)
        assert claims.get(alloc) == [0]
        await w.tick()

        cmd = await call(c, "alloc_run", {"alloc_id": alloc, "command": 'echo "CVD=$CUDA_VISIBLE_DEVICES"; hostname',
                                          "wait_s": 25})
        assert cmd["rc"] == 0, cmd["summary"]
        assert "CVD=0" in cmd["out_tail"]
        assert cmd["cmd_id"] == f"{alloc}.c1"

        # a second allocation must not be given the device the first one holds
        st = await call(c, "cluster_status", {"cluster": HOST, "detail": "gpus"})
        assert {g["index"]: g["held_by"] for g in st["gpus"]}[0] == alloc

        out = await call(c, "job_control", {"ids": [alloc], "action": "cancel"})
        assert out["results"][0]["accepted"] is True
        await w.tick_until(alloc, ("CANCELLED", "COMPLETED"))
        assert (await w.service.device_claims(HOST)).get(alloc) is None


# -- refusals ---------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_queue_only_tools_say_what_to_use_instead(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        text = await call_err(c, "plan_job", {"job": spec()})
        assert "E_NO_SCHEDULER" in text and "no queue to rank" in text
        assert "submit_job" in text and HOST in text

        r = await call(c, "submit_job", {"job": spec(command="sleep 60"), "wait_s": 30})
        held = await call(c, "job_control", {"ids": [r["handle"]], "action": "hold"})
        assert held["results"][0]["accepted"] is False
        assert "E_NO_SCHEDULER" in (held["results"][0]["message"] or "")
        await call(c, "job_control", {"ids": [r["handle"]], "action": "cancel"})


@pytest.mark.asyncio
async def test_rebalance_and_plan_ignore_machines_entirely(machine, tmp_path):
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        out = await call(c, "rebalance", {"dry_run": True})
        assert out["proposals"] == []
        # with only a machine configured, an unpinned plan_job has nothing to rank and says so
        text = await call_err(c, "plan_job", {"job": spec()})
        assert "E_NO_SCHEDULER" in text and "no queue to rank" in text
        # naming the machine explicitly is refused the same way
        pinned = await call_err(c, "plan_job", {"job": spec(cluster=HOST)})
        assert "plain machine" in pinned


# -- the ledger is the same ledger ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_lost_launch_reply_is_confirmed_not_relaunched(machine, tmp_path):
    """``host-launch.sh`` is idempotent: a second call returns the pid the first one recorded (14.4)."""
    async with World(tmp_path, machine) as w:
        caps = await w.service.caps(HOST)
        sha = await w.service.helpers_ready(HOST)
        client = w.service.client(HOST)
        ctrl = f"{caps['control_root']}/jobs/manual/a1"
        await client.mkdirs([ctrl])
        await client.write_file(f"{ctrl}/env.sh", "export SLURM_MCP_TIMELIMIT_S=0\n")
        await client.write_file(f"{ctrl}/run.sh",
                                "#!/bin/bash\n"
                                f"printf '%s\\n' \"$$\" > {ctrl}/pid.tmp.$$ && mv -f {ctrl}/pid.tmp.$$ {ctrl}/pid\n"
                                "sleep 20\n", executable=True)
        first = await client.launch(ctrl, "t-token", f"{ctrl}/run.sh", bin_dir=client.helper_bin_dir(sha))
        assert first["status"] == "ok" and first["pid"] > 0
        second = await client.launch(ctrl, "t-token", f"{ctrl}/run.sh", bin_dir=client.helper_bin_dir(sha))
        assert second["status"] == "ok" and second["pid"] == first["pid"]
        assert "already launched" in (second.get("stderr") or "")
        confirmed = await client.confirm_launch(ctrl)
        assert confirmed["pid"] == first["pid"] and confirmed["alive"] is True
        await client.reap(first["pid"])
# -- a mixed fleet ----------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_auto_placement_never_picks_the_machine(machine, trace_cluster, tmp_path):
    """With both kinds configured, `submit_job` without a cluster goes to the queue it can rank.

    The machine is listed first on purpose: it used to become the job's home simply by being first in the
    config, which would have run work on a shared lab box nobody asked to use (design section 14.8).
    """
    os.environ["SLURM_MCP_PASSWORD_FAKE_TRACE"] = SSH_PASSWORD
    cluster_profile = ClusterProfile(name="fake-trace", host=trace_cluster.host, user=SSH_USER,
                                     port=trace_cluster.port, auth="password",
                                     remote_root=trace_cluster.env["HOME"] + "/work")
    w = World(tmp_path, machine)
    w.registry.profiles["fake-trace"] = cluster_profile          # the machine stays first in the mapping
    async with w, Client(w.server) as c:
        assert list(w.registry.names())[0] == HOST
        rows = await call(c, "clusters", {"refresh": True})
        kinds = {r["name"]: r["scheduler"] for r in rows["clusters"]}
        assert kinds == {HOST: "none", "fake-trace": "slurm"}

        # unpinned: ranked across the cluster's partitions, and never placed on the machine
        auto = await call(c, "submit_job", {"job": spec(name="auto", command="echo auto",
                                                       time_="00:10:00", gpus=1), "wait_s": 45})
        assert auto["cluster"] == "fake-trace", auto["summary"]
        assert auto["target"] and auto["target"].startswith("fake-trace:")

        # plan_job ranks the cluster and says nothing about the machine
        plan = await call(c, "plan_job", {"job": spec(name="planned", gpus=1), "max_options": 4})
        assert plan["options"] and all(o["target"].startswith("fake-trace:") for o in plan["options"])

        # naming the machine runs it there
        pinned = await call(c, "submit_job", {"job": spec(name="pinned", command="echo pinned",
                                                         cluster=HOST), "wait_s": 30})
        assert pinned["cluster"] == HOST and pinned["state"] == "RUNNING"
        await call(c, "job_control", {"ids": [auto["handle"], pinned["handle"]], "action": "cancel"})
@pytest.mark.asyncio
async def test_two_queued_jobs_resumed_in_one_tick_get_different_devices(machine, tmp_path):
    """Both jobs judge the same device view, so the tick must not hand the emptiest GPU to both (14.7)."""
    for index in range(4):
        machine.busy_gpu(index, pid=500000 + index)
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        await call(c, "clusters", {"refresh": True})
        a = await call(c, "submit_job", {"job": spec(name="a", command="sleep 120", time_="01:00:00"),
                                        "wait_s": 20})
        b = await call(c, "submit_job", {"job": spec(name="b", command="sleep 120", time_="01:00:00"),
                                        "wait_s": 20})
        assert a["state"] == "QUEUED" and b["state"] == "QUEUED"

        # two devices come free at once
        state = machine.gpu_state()
        for gpu in state["gpus"]:
            if int(gpu["index"]) in (0, 1):
                gpu["mem_used"], gpu["util"] = 10, 0
        machine.set_gpu_state(gpus=state["gpus"],
                              apps=[p for p in state["apps"] if p["pid"] not in (500000, 500001)])

        await w.tick()
        claims = await w.service.device_claims(HOST)
        assert sorted(claims.get(a["handle"], [])) and sorted(claims.get(b["handle"], []))
        assert claims[a["handle"]] != claims[b["handle"]], claims
        assert sorted(claims[a["handle"]] + claims[b["handle"]]) == [0, 1]
        await call(c, "job_control", {"ids": [a["handle"], b["handle"]], "action": "cancel"})
# -- regressions from the first real machine (drc, 2026-09-12) ---------------------------------------

@pytest.mark.asyncio
async def test_a_profile_without_remote_root_still_gets_absolute_paths(machine, tmp_path):
    """Paths derived before discovery read "$HOME", which neither SFTP nor a single-quoted `source` expands.

    Every test above sets an absolute remote_root, so none of them could see this: on the real machine (no
    remote_root in the profile) the run script died before writing a status -- the job went LOST -- and every
    output glob was a literal "$HOME/..." that matched nothing. The submit path now re-derives once caps are in.
    """
    async with World(tmp_path, machine, profile=profile_for(machine, remote_root=None)) as w, \
            Client(w.server) as c:
        # deliberately no clusters()/cluster_status() first: caps are cold, exactly as in a fresh session
        r = await call(c, "submit_job", {"job": spec(command='echo "made it" > made.txt; echo ok',
                                                    gpus=1, outputs=["made.txt"]), "wait_s": 30})
        handle = r["handle"]
        row = await w.store.read(lambda conn: w.store.get_job(conn, handle))
        for field in ("ctrl_root", "ctrl_dir", "workdir", "stdout_path", "stderr_path"):
            assert row[field] and "$HOME" not in row[field], (field, row[field])
            assert row[field].startswith("/"), (field, row[field])
        done = await w.tick_until(handle, ("COMPLETED", "FAILED", "LOST"))
        assert str(done["state"]) == "COMPLETED", str(done["state"])
        logs = await call(c, "job_logs", {"id": handle})
        assert "ok" in logs["out"]["text"]


@pytest.mark.asyncio
async def test_collect_right_after_a_job_finishes_still_gets_the_outputs(machine, tmp_path):
    """A machine job can start and end inside one tool call, so its outputs are always "modified seconds ago".

    The transfer layer skips files younger than IN_PROGRESS_S in case they are still being written; for a job
    that has reached a terminal state that guard would silently return nothing, which is what the real machine
    did. collect_results now waits the quiet period out once, within the caller's own wait budget.
    """
    local = tmp_path / "out"
    async with World(tmp_path, machine) as w, Client(w.server) as c:
        r = await call(c, "submit_job", {"job": spec(command='echo fresh > fresh.txt; echo done', gpus=0,
                                                    outputs=["fresh.txt"]), "wait_s": 30})
        handle = r["handle"]
        row = await w.tick_until(handle, ("COMPLETED",))
        # The ticks of this harness are slow enough that the output would age out of the guard window on its
        # own, so rewrite it here: "terminal job, output written a second ago" is the case the real machine hit.
        await call(c, "remote_write", {"cluster": HOST, "path": f"{row['workdir']}/fresh.txt", "text": "fresh\n"})
        out = await call(c, "collect_results", {"ids": [handle], "local_dir": str(local), "wait_s": 60})
        assert out["jobs"][0]["files"] >= 1, f"{out['summary']} / {out['jobs'][0].get('note')}"
        got = {p.name: p.read_text(encoding="utf-8").strip() for p in local.rglob("fresh.txt")}
        assert got and list(got.values())[0] == "fresh", got
@pytest.mark.asyncio
async def test_devices_added_after_startup_are_used_without_a_restart(tmp_path):
    """Someone plugs two more cards into the machine while the server is up (design section 14.3).

    The device list a decision is made from is the tick's snapshot, not the 24 h discovery cache, so new GPUs
    become usable as soon as a tick sees them -- no restart, no refresh flag. Only the summary figures that come
    from discovery (gpu_count, driver version, CUDA) wait for a refresh, and this pins that difference too.
    """
    async with fake_host(HOST, gpus=2) as machine:
        async with World(tmp_path, machine) as w, Client(w.server) as c:
            before = await call(c, "clusters", {"refresh": True})
            row = next(r for r in before["clusters"] if r["name"] == HOST)
            assert (row["gpus_free"], row["gpus_total"]) == (2, 2), row

            # two more cards appear, keeping the first two exactly as they were
            state = machine.gpu_state()
            grown = fakehost.default_state(4)
            grown["gpus"][0], grown["gpus"][1] = state["gpus"][0], state["gpus"][1]
            machine.set_gpu_state(gpus=grown["gpus"])

            await w.tick()                      # what the monitor loop does on its own
            after = await call(c, "clusters", {})        # no refresh flag
            row = next(r for r in after["clusters"] if r["name"] == HOST)
            assert (row["gpus_free"], row["gpus_total"]) == (4, 4), row

            st = await call(c, "cluster_status", {"cluster": HOST, "detail": "gpus"})
            assert [g["index"] for g in st["gpus"]] == [0, 1, 2, 3]
            assert st["machine"]["gpus_total"] == 4
            # the discovery cache is still the old machine, and that is the documented difference
            assert (w.service.caps_cached(HOST) or {})["gpu_count"] == 2

            # a job can have a device that did not exist when the server started
            claimed = await w.service.device_claims(HOST)
            r = await call(c, "submit_job", {"job": spec(command='echo "CVD=$CUDA_VISIBLE_DEVICES"', gpus=3),
                                            "wait_s": 30})
            assert r["state"] == "RUNNING", r["summary"]
            claimed = (await w.service.device_claims(HOST))[r["handle"]]
            assert len(claimed) == 3, claimed                 # impossible on the 2-GPU machine it started with
            await w.tick_until(r["handle"], ("COMPLETED",))
            logs = await call(c, "job_logs", {"id": r["handle"]})
            assert f"CVD={','.join(str(d) for d in claimed)}" in logs["out"]["text"]

            # a refresh brings the discovery figures in line too
            fresh = await call(c, "cluster_status", {"cluster": HOST, "refresh": True})
            assert fresh["machine"]["gpus_total"] == 4
            assert (w.service.caps_cached(HOST) or {})["gpu_count"] == 4
