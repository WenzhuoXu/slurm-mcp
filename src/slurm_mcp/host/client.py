"""``HostClient``: typed operations for a machine with no scheduler (design section 14.3).

It **subclasses** :class:`~slurm_mcp.slurm.client.SlurmClient` rather than reimplementing it, because
everything that layer does below the scheduler is identical on a machine: the exec and SFTP routing of section
2.3, atomic writes, directory listings, bounded reads, helper deployment, path expansion and the per-cluster
timeout. What differs is the scheduler layer, and that is what this class replaces -- ``discover``, ``tick``,
``snapshot``, ``cancel`` -- plus the launch path a machine needs and a cluster does not (``launch``,
``signal_job``, ``reap``). The SLURM-only operations are overridden to refuse with ``E_NO_SCHEDULER`` naming
what to use instead, so no caller can reach ``sbatch`` on a box that has none.

The inheritance is deliberate and narrow: a ``HostClient`` is substitutable wherever the file and exec layer is
used (transfers, ``remote_*``, ``run_command``), and nowhere else, because the Monitor, Submitter and
AllocManager branch on ``config.is_host`` before they touch the scheduler.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

from ..errors import err
from ..slurm.client import SlurmClient
from ..slurm.parse import IncompleteProbe
from ..transport import CommandTimeout, ConnectionDropped
from . import commands
from . import parse as P

log = logging.getLogger("slurm_mcp.host.client")


class HostClient(SlurmClient):
    """One plain machine. Construction is identical to :class:`SlurmClient` (the registry builds both)."""

    scheduler = "none"

    # -- discovery ---------------------------------------------------------------------------------------

    async def discover(self) -> dict[str, Any]:
        """Run the section-14.2 probe and parse it into the caps dict cached as ``kv.caps.<name>``.

        Never raises on a missing tool: a machine with no ``nvidia-smi`` discovers zero GPUs and is still a
        perfectly good CPU host. The clock is taken from the machine itself, like every other timestamp
        (design rule 5).
        """
        res = await self.run(commands.discovery(self.profile), timeout=max(self.cmd_timeout_s, 120))
        sections = P.parse_sections(res.stdout)
        caps = P.parse_discovery(sections, self.profile, cluster=self.cluster)
        caps["probe_rc"] = res.returncode
        if caps.get("tz_offset_s") is not None:
            self.clock.tz_offset_s = int(caps["tz_offset_s"])
        self.clock.epoch_format = True
        if caps.get("remote_now") is not None:
            self.clock.update_from_remote(int(caps["remote_now"]))
        if not caps.get("gpus"):
            log.info("%s: no GPUs reported (nvidia-smi rc=%s); treating it as a CPU machine",
                     self.cluster, caps.get("nvidia_smi_rc"))
        return caps

    # -- tick / snapshot ---------------------------------------------------------------------------------

    async def tick(self, pids: Sequence[object] = (), ctrl_dirs: Sequence[str] = (),
                   rc_paths: Sequence[str] = (), *, gpus: bool = True) -> dict[str, Any]:
        """One monitor tick (design section 14.3) as one or more composite execs.

        Returns ``{now, host, pids: {pid: alive}, files: {ctrl_dir: {...}}, cmds: {path: rc}, gpus, load, mem,
        rc, healthy, tick_local}``. ``healthy`` means the machine answered with a clock line; unlike a cluster
        tick there is no query whose non-zero rc invalidates the probe, because every section here is
        optional. A probe without ``::END`` still raises :class:`IncompleteProbe` and is discarded whole.
        """
        merged: dict[str, tuple[list[str], int | None]] = {}
        for exec_text in commands.tick(list(pids), list(ctrl_dirs), list(rc_paths), gpus=gpus):
            res = await self.run(exec_text, timeout=self.cmd_timeout_s)
            for name, (lines, rc) in P.parse_sections(res.stdout).items():
                if name in merged:
                    old_lines, old_rc = merged[name]
                    merged[name] = (old_lines + lines, old_rc if old_rc else rc)
                else:
                    merged[name] = (lines, rc)

        def sec(name: str) -> list[str]:
            return list(merged.get(name, ([], None))[0])

        now = P.parse_now(merged)
        if now is not None:
            self.clock.update_from_remote(now[0])
        files = P.parse_files(sec("FILES"))
        for entry in files.values():                  # `tr` turned the newline of pid/heartbeat into a space
            for k, v in list(entry.items()):
                if isinstance(v, str):
                    entry[k] = v.strip()
        devices = P.parse_gpus(sec("GPU"))
        return {
            "now": now[0] if now else None,
            "host": now[1] if now else None,
            "pids": P.parse_pids(sec("PIDS")),
            "files": files,
            "cmds": P.parse_cmds(sec("CMDS")),
            "gpus": P.gpus_with_procs(devices, P.parse_gpu_procs(sec("GPUPROC")), P.parse_ps(sec("PS"))),
            "load": P.parse_load(sec("LOAD")),
            "mem": P.parse_mem(sec("MEM")),
            "rc": {name: merged[name][1] for name in merged if name not in ("_pre", "NOW")},
            "healthy": now is not None,
            "tick_local": time.time(),
        }

    async def snapshot(self) -> dict[str, Any]:
        """The machine load snapshot: ``{ts, host, gpus, load, mem, rc, partitions, fetched_local}``.

        ``partitions`` is ``{}`` so the snapshot is shape-compatible with a cluster's wherever a caller does
        not care which kind it has.
        """
        res = await self.run(commands.snapshot(), timeout=self.cmd_timeout_s)
        snap = P.parse_snapshot(P.parse_sections(res.stdout))
        if snap.get("ts") is not None:
            self.clock.update_from_remote(int(snap["ts"]))
        snap["partitions"] = {}
        snap["fetched_local"] = time.time()
        return snap

    # -- launch / signal ---------------------------------------------------------------------------------

    async def launch(self, ctrl_dir: str, token: str, run_script: str, *, stdout: str | None = None,
                     stderr: str | None = None, bin_dir: str | None = None) -> dict[str, Any]:
        """``host-launch.sh`` (design section 14.4), ``idempotent=False`` -- the analogue of ``submit``.

        Returns :func:`host.parse.parse_launch`: ``{"status": "ok", pid, stderr}``, ``{"status": "err", rc,
        stderr}`` or ``{"status": "ambiguous", error}``. A timeout or a dropped channel is ambiguous, never a
        failure: the payload may be running, and the pid file on the machine is what settles it.
        """
        cmd = commands.launch(bin_dir or self.helper_bin_dir(), ctrl_dir, token, run_script,
                              stdout=stdout, stderr=stderr)
        try:
            res = await self.run(cmd, timeout=self.cmd_timeout_s, idempotent=False)
        except CommandTimeout as e:
            return {"status": "ambiguous", "pid": None, "stderr": e.stdout or "",
                    "error": f"timeout after {e.timeout}s"}
        except ConnectionDropped as e:
            return {"status": "ambiguous", "pid": None, "stderr": "",
                    "error": f"connection dropped: {e.reason}"}
        out = P.parse_launch(res.stdout)
        out["rc_exec"] = res.returncode
        if res.returncode != 0 and out["status"] == "ambiguous":
            out["error"] = (res.stderr.strip() or out.get("error") or "")[:500]
        return out

    async def confirm_launch(self, ctrl_dir: str) -> dict[str, Any]:
        """Read the ctrl dir after an ambiguous launch: ``{pid, status, alive}`` (design section 14.4).

        The pid file is written by the run script before anything else, so its presence means the payload was
        started exactly once -- which is why a lost reply is recovered here and never by launching again.
        """
        out = await self.tick([], [ctrl_dir], [], gpus=False)
        entry = out["files"].get(ctrl_dir) or {}
        pid = entry.get("pid")
        try:
            pid_int = int(str(pid).strip()) if pid not in (None, "") else None
        except ValueError:
            pid_int = None
        alive: bool | None = None
        if pid_int is not None:
            live = await self.tick([pid_int], [], [], gpus=False)
            alive = bool(live["pids"].get(pid_int))
        return {"pid": pid_int, "status": entry.get("status.json"), "alive": alive,
                "heartbeat": entry.get("heartbeat")}

    async def signal_job(self, ctrl_dir: str, pid: object, signal: str = "TERM", *,
                         mark_cancel: bool = True) -> dict[str, Any]:
        """Signal one job (design section 14.5): ``{ok, gone, stdout}``; a process already gone is not an error."""
        res = await self.run(commands.signal_job(ctrl_dir, pid, signal, mark_cancel=mark_cancel),
                             timeout=self.cmd_timeout_s, idempotent=False)
        return {"ok": res.ok, "gone": "::GONE" in res.stdout, "stdout": res.stdout, "stderr": res.stderr,
                "rc": res.returncode}

    async def reap(self, pid: object) -> dict[str, Any]:
        """SIGKILL a process group that ignored TERM (section 14.5 cancel grace)."""
        res = await self.run(commands.reap(pid), timeout=self.cmd_timeout_s, idempotent=False)
        return {"ok": res.ok, "stdout": res.stdout, "rc": res.returncode}

    async def release_agent(self, ctrl_dir: str, pid: object | None = None) -> dict[str, Any]:
        """Ask an allocation agent to exit (section 14.6): ``{ok, alive}``."""
        res = await self.run(commands.release_alloc(ctrl_dir, pid), timeout=self.cmd_timeout_s)
        return {"ok": res.ok, "alive": "::ALIVE" in res.stdout, "stdout": res.stdout, "rc": res.returncode}

    async def cancel(self, ids: Sequence[object], signal: str | None = None, full: bool = False,
                     batch: bool = False, *, ctrl_dirs: Sequence[str] | None = None) -> dict[str, Any]:
        """The ``scancel`` analogue: signal each pid (``ids`` are pids on a machine).

        ``ctrl_dirs`` (parallel to ``ids``) lets the caller mark ``cancel.requested`` first, which is how
        ``wrap.sh`` tells a cancel from a time limit; without it the signal is still delivered and the
        classification falls back to the signal itself.
        """
        dirs = list(ctrl_dirs or [])
        results: list[dict[str, Any]] = []
        for n, pid in enumerate(ids):
            ctrl = dirs[n] if n < len(dirs) else ""
            results.append(await self.signal_job(ctrl or ".", pid, signal or "TERM", mark_cancel=bool(ctrl)))
        return {"ok": all(r["ok"] for r in results) if results else True,
                "gone": [bool(r["gone"]) for r in results], "errors": {}, "results": results,
                "stdout": "\n".join(r["stdout"] for r in results), "stderr": ""}

    # -- refusals: everything that needs a queue ---------------------------------------------------------

    def _no_scheduler(self, what: str, instead: str) -> Exception:
        return err("E_NO_SCHEDULER", f"{what} needs SLURM and {self.cluster} has no scheduler",
                   cluster=self.cluster,
                   fix=f"{instead} (cluster_status('{self.cluster}') shows the machine and its GPUs)")

    async def submit(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise self._no_scheduler("sbatch", "the host launch path is used automatically for submit_job here")

    async def test_only(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise self._no_scheduler("sbatch --test-only", "a machine has no queue, so there is nothing to estimate")

    async def hold(self, ids: Sequence[object]) -> dict[str, Any]:
        raise self._no_scheduler("scontrol hold", "cancel the job and submit it again when you want it to run")

    async def release(self, ids: Sequence[object]) -> dict[str, Any]:
        raise self._no_scheduler("scontrol release", "nothing is held: a machine runs jobs as soon as devices free")

    async def requeue(self, ids: Sequence[object]) -> dict[str, Any]:
        raise self._no_scheduler("scontrol requeue", "submit the job again; a machine cannot requeue")

    async def update_dependency(self, job_id: object, deps: str | Sequence[str]) -> dict[str, Any]:
        raise self._no_scheduler("scontrol update Dependency", "order the work yourself, or run it on a cluster")

    async def show_job(self, job_id: object) -> dict[str, Any] | None:
        raise self._no_scheduler("scontrol show job", "job_status(['<handle>']) reads the ledger and the ctrl dir")

    async def recheck_pending(self) -> dict[int, str] | None:
        return None                       # nothing pends on a machine; the Monitor treats None as "no queue"

    async def backfill_history(self, user: str | None = None) -> list[dict[str, Any]]:
        return []                         # no queue, so no wait history to learn from

    async def helper_version(self, control_root: str | None = None) -> str | None:
        return await super().helper_version(control_root)


__all__ = ["HostClient", "IncompleteProbe"]
