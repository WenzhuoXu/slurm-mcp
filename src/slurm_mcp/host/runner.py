"""``HostRunner``: starting, holding and stopping work on a machine with no scheduler (design section 14.4-14.6).

This is the Submitter's other half. On a cluster, steps 6 and 7 of section 5.1 render an sbatch script and hand
it to ``submit.sh``; on a machine they pick the GPUs, render ``run.sh`` and hand it to ``host-launch.sh``. The
ledger bookkeeping is deliberately identical -- the same attempt states (``INTENT`` -> ``UNCONFIRMED`` ->
``ACTIVE``), the same ``submitted``/``started``/``submit_failed`` events, the same rule that an ambiguous reply
is never a failure -- so the tools, the event log and the recovery sweep cannot tell the two apart.

Three things are genuinely different and all three live here:

* **Nothing queues.** A job that cannot have its devices is held in *our* ledger as ``QUEUED`` and started by a
  later tick, which is the same mechanism a cluster uses when a pending cap is full (section 5.1 step 5).
* **The scheduler's id is a pid.** ``attempts.slurm_id`` holds it, because every reader of that column treats it
  as an opaque id of the thing that runs, and a pid is exactly that on a machine.
* **Devices are claimed, not allocated.** The claim is a ``kv`` row; the truth is what ``nvidia-smi`` reports.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any

from ..errors import SlurmMcpError, err
from ..models import JobSpec, Target
from ..slurm.states import AttemptState, JobState
from . import HOST_PARTITION
from . import gpus as G

log = logging.getLogger("slurm_mcp.host.runner")

RUN_SCRIPT = "run.sh"
SNAPSHOT_FRESH_S = 5.0          # how old a device view may be when a placement decision is made
# A job asking for no GPU still gets CUDA_VISIBLE_DEVICES set, to the empty string: that is what keeps a CPU
# job from grabbing an idle device by accident, which on a shared machine is the rudest thing it could do.
NO_DEVICES = ""


def host_target(cluster: str) -> Target:
    """The single target a machine offers. ``drc:local`` reads like any other target key in events and tools."""
    return Target(cluster=cluster, partitions=[HOST_PARTITION])


class HostRunner:
    """Attached as ``service.attach("host", HostRunner(service))``."""

    def __init__(self, service: Any) -> None:
        self.service = service

    @property
    def store(self) -> Any:
        return self.service.store

    @property
    def events(self) -> Any:
        return self.service.events

    def _client(self, cluster: str) -> Any:
        return self.service.client(cluster)

    # -- device arbitration --------------------------------------------------------------------------------

    async def choose_devices(self, cluster: str, spec: JobSpec, *, exclude_handle: str | None = None,
                             refresh: bool = True) -> G.Selection:
        """Pick the devices for one job (design section 14.7).

        ``refresh`` takes a fresh snapshot, because a decision made on a 60-second-old view of a shared machine
        is a decision made on someone else's job.
        """
        profile = self.service.profile(cluster)
        if refresh:
            try:
                # Not max_age_s=0: the host tick writes its own device view into the same cache a moment before
                # it resumes queued jobs, and re-probing once per job would cost one SSH round trip each.
                snap = await self.service.snapshot(cluster, max_age_s=SNAPSHOT_FRESH_S)
            except SlurmMcpError as e:                 # an unreachable machine is reported by the caller
                log.info("%s: device snapshot failed (%s); falling back to the discovery cache", cluster, e)
                snap = {}
        else:
            snap = await self.service.snapshot(cluster)
        devices = list(snap.get("gpus") or (self.service.caps_cached(cluster) or {}).get("gpus") or [])
        claims = await self.service.device_claims(cluster)
        if exclude_handle:
            claims = G.without_claim(claims, exclude_handle)
        return G.select(devices, int(spec.resources.gpus or 0), exclude=profile.gpus_exclude,
                        max_gpus=profile.max_gpus, held=G.claims_to_held(claims),
                        gpu_types=spec.resources.gpu_types)

    def _selectable(self, cluster: str, selection: G.Selection) -> int:
        """How many devices this machine could *ever* give us: total, minus exclusions, capped by ``max_gpus``.

        A request above this never becomes satisfiable, however long it waits (design section 14.7).
        """
        profile = self.service.profile(cluster)
        total = max(0, selection.total - len(set(profile.gpus_exclude)))
        if profile.max_gpus is not None:
            total = min(total, int(profile.max_gpus))
        return total

    async def claim(self, cluster: str, handle: str, devices: Sequence[int]) -> None:
        """Record which devices a handle holds (``kv.host_devices.<cluster>``)."""
        key = G.devices_key(cluster)

        def fn(conn: Any) -> None:
            claims = self.store.kv_get(conn, key) or {}
            self.store.kv_set(conn, key, G.with_claim(claims, handle, devices))
        await self.store.write(fn)

    def release_claim_sync(self, conn: Any, cluster: str, handle: str) -> None:
        """Drop a handle's claim inside the caller's transaction (the Monitor does this on every terminal state)."""
        key = G.devices_key(cluster)
        claims = self.store.kv_get(conn, key) or {}
        if str(handle) in claims:
            self.store.kv_set(conn, key, G.without_claim(claims, handle))

    async def release_claim(self, cluster: str, handle: str) -> None:
        await self.store.write(lambda c: self.release_claim_sync(c, cluster, handle))

    # -- the launch pipeline -------------------------------------------------------------------------------

    async def run_pipeline(self, handle: str, row: Mapping[str, Any], spec: JobSpec, prepared: Any,
                           pl: Mapping[str, Any]) -> None:
        """Steps 5-7 of section 5.1 for a machine, called by :class:`~slurm_mcp.submitter.Submitter`.

        Holds the job locally when the devices are not free, otherwise renders and launches it. Raises only
        what the Submitter already handles (``SlurmMcpError``), and leaves the attempt ``UNCONFIRMED`` when the
        launch reply was lost -- the Monitor confirms it from the pid file.
        """
        submitter = self.service.components.get("submitter")
        cluster = row["cluster"]
        kind = pl.get("kind") or row.get("kind") or "job"
        target = host_target(cluster)
        await self._set_target(handle, target)
        selection = await self.choose_devices(cluster, spec, exclude_handle=handle)
        if not selection.enough:
            want = int(spec.resources.gpus or 0)
            if want > self._selectable(cluster, selection):
                # Waiting for devices that can never be free is not patience, it is a hang: fail instead.
                e = err("E_NO_GPU_FREE",
                        f"{cluster} cannot ever give {want} GPU(s): {selection.summary()}", cluster=cluster)
                if submitter is not None:
                    await submitter._fail(handle, cluster, e, reason=f"E_NO_GPU_FREE: {selection.summary()}"[:500])
                raise e
            why = f"waiting for {want} GPU(s): {selection.blockers()}"
            if submitter is not None:
                await submitter._hold_locally(handle, cluster, target, why[:500])
            return
        await self._render_and_launch(handle, row, spec, prepared, pl, kind=kind, target=target,
                                      devices=selection.devices)

    async def _set_target(self, handle: str, target: Target) -> None:
        def fn(conn: Any) -> None:
            att = self.store.current_attempt(conn, handle)
            if att is not None:
                self.store.update_attempt(conn, int(att["id"]), target_json=target.model_dump())
        await self.store.write(fn)

    async def _render_and_launch(self, handle: str, row: Mapping[str, Any], spec: JobSpec, prepared: Any,
                                 pl: Mapping[str, Any], *, kind: str, target: Target,
                                 devices: Sequence[int]) -> None:
        from .. import render                          # deferred: render imports models, not this module

        cluster = row["cluster"]
        client = self._client(cluster)
        caps = await self.service.caps(cluster)
        submitter = self.service.components.get("submitter")
        notes: list[str] = submitter.notes.setdefault(handle, []) if submitter is not None else []
        attempt_no = int(row["attempt_no"])
        token = row["token"]
        ctrl_dir, workdir = row["ctrl_dir"], row["workdir"]
        sha8 = caps.get("helper_sha8") or client.helper_bin_dir().rsplit("/", 1)[-1]
        control_root = caps.get("control_root") or client.control_root()
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        visible = ",".join(str(d) for d in devices) if devices else NO_DEVICES
        env = dict(spec.env)
        if "CUDA_VISIBLE_DEVICES" in env:
            # The spec said which devices to use, so it wins -- but say so, because the claim in the ledger and
            # what the payload can see no longer agree.
            visible = env["CUDA_VISIBLE_DEVICES"]
            notes.append(f"job.env pins CUDA_VISIBLE_DEVICES={visible!r}, so the devices picked for it "
                         f"({','.join(str(d) for d in devices) or 'none'}) were not applied")
        else:
            env["CUDA_VISIBLE_DEVICES"] = visible
        # A machine has no %j to expand, so the paths are fixed per attempt and known before the launch.
        user = caps.get("user") or self.service.profile(cluster).user
        stdout_path = _expand(row.get("stdout_pattern"), ctrl_dir, "stdout", name=spec.name, user=user,
                              stem=handle)
        stderr_path = _expand(row.get("stderr_pattern"), ctrl_dir, None, name=spec.name, user=user,
                              stem=handle)
        # The default patterns give both streams the same file; redirecting twice to one file would let the two
        # appends overwrite each other, so merge with 2>&1 instead (the ledger keeps both paths pointing there).
        launch_stderr = stderr_path if stderr_path != stdout_path else None
        warnings = list(_spec_warnings(spec, caps))
        for w in warnings:
            if w not in notes:
                notes.append(w)
        if kind == "alloc":
            run_script = render.render_host_alloc_run(
                spec, handle, attempt_no, token, ctrl_dir, workdir, control_root, sha8,
                idle_release_s=int(pl.get("idle_release_s") or 0), rendered_at=stamp)
        else:
            run_script = render.render_host_run(spec, handle, attempt_no, token, ctrl_dir, workdir, control_root,
                                                sha8, rendered_at=stamp)
        files: dict[str, str] = {RUN_SCRIPT: run_script, "env.sh": render.render_env_sh(spec, env=env)}
        if kind != "alloc":
            files["user_body.sh"] = render.render_user_body(spec, getattr(prepared, "script_text", None))
        files["spec.json"] = json.dumps(
            {"handle": handle, "attempt": attempt_no, "token": token, "cluster": cluster, "scheduler": "none",
             "target": target.model_dump(), "spec": spec.model_dump(), "gpu_devices": list(devices),
             "cuda_visible_devices": visible}, indent=1, sort_keys=True, default=str) + "\n"
        if submitter is not None:
            submitter.phase[handle] = "rendering"
        dirs = [workdir, ctrl_dir] + [p.rsplit("/", 1)[0] for p in (stdout_path, stderr_path) if p and "/" in p]
        await self.service._guard(cluster, client.mkdirs(sorted({d for d in dirs if d})))
        for name, text in files.items():
            out = await self.service._guard(cluster, client.write_file(f"{ctrl_dir}/{name}", text, "overwrite",
                                                                      mkdirs=True, executable=name.endswith(".sh")))
            for w in out.get("warnings") or []:
                if w not in notes:
                    notes.append(w)
        # Intent before the side effect (design rule 3): UNCONFIRMED is written before host-launch.sh runs, so
        # INTENT always means "nothing was started".
        invoked = time.time()
        launch_line = f"host-launch.sh {ctrl_dir} -- {ctrl_dir}/{RUN_SCRIPT} (CUDA_VISIBLE_DEVICES={visible or 'none'})"

        def mark(conn: Any) -> int:
            att = self.store.current_attempt(conn, handle)
            self.store.update_attempt(conn, int(att["id"]), state=AttemptState.UNCONFIRMED, invoked_local=invoked,
                                      submit_line=launch_line, target_json=target.model_dump())
            self.store.update_job(conn, handle, state=JobState.SUBMITTING, reason=None)
            return int(att["id"])
        attempt_id = await self.store.write(mark)
        if submitter is not None:
            submitter.phase[handle] = "launching"
        out = await client.launch(ctrl_dir, token, f"{ctrl_dir}/{RUN_SCRIPT}", stdout=stdout_path,
                                  stderr=launch_stderr, bin_dir=client.helper_bin_dir(sha8))
        status = out.get("status")
        if status == "ok":
            await self._confirm(handle, attempt_id, cluster, row, spec, target, out, devices=devices,
                                kind=kind, stdout_path=stdout_path, stderr_path=stderr_path,
                                launch_line=launch_line, notes=notes)
            return
        if status == "err":
            stderr = (out.get("stderr") or "").strip()
            first = stderr.splitlines()[0][:200] if stderr else f"host-launch.sh ERR {out.get('rc')}"
            e = err("E_LAUNCH_FAILED", f"{cluster}: {first}", cluster=cluster)
            if submitter is not None:
                await submitter._fail(handle, cluster, e, reason=f"E_LAUNCH_FAILED: {first}", stderr=stderr)
            raise e
        why = out.get("error") or "no PID/ERR line"
        notes.append(f"launch reply ambiguous ({why}); awaiting confirmation from the pid file")
        await self.store.write(lambda c: self.store.update_attempt(c, attempt_id, reason=f"ambiguous: {why}"[:500]))
        if submitter is not None:
            submitter.phase[handle] = "being confirmed"
        await self._kick(cluster)

    async def _confirm(self, handle: str, attempt_id: int, cluster: str, row: Mapping[str, Any], spec: JobSpec,
                       target: Target, out: Mapping[str, Any], *, devices: Sequence[int], kind: str,
                       stdout_path: str | None, stderr_path: str | None, launch_line: str,
                       notes: list[str]) -> None:
        """``PID`` parsed: attempt ``ACTIVE``, job ``RUNNING``, devices claimed, ``submitted`` + ``started``.

        A machine has no queue, so the job is running the moment the launcher answers -- there is no PENDING
        phase to wait through and no estimated start to report.
        """
        pid = str(out["pid"])
        now_ts = self.service.clock(cluster).remote_now()
        caps = self.service.caps_cached(cluster) or {}
        node = caps.get("hostname") or self.service.profile(cluster).host
        visible = ",".join(str(d) for d in devices) if devices else None
        submitter = self.service.components.get("submitter")

        def fn(conn: Any) -> None:
            self.store.update_attempt(conn, attempt_id, slurm_id=pid, state=AttemptState.ACTIVE,
                                      confirmed_local=time.time(), submit_ts=now_ts, stdout_path=stdout_path,
                                      stderr_path=stderr_path, submit_line=launch_line, node=node, reason=None)
            self.store.update_job(conn, handle, state=JobState.RUNNING, submit_ts=now_ts, start_ts=now_ts,
                                  slurm_state=None, est_start_ts=None, last_seen_ts=now_ts, reason=None,
                                  alloc_ready=0)
            claims = self.store.kv_get(conn, G.devices_key(cluster)) or {}
            self.store.kv_set(conn, G.devices_key(cluster), G.with_claim(claims, handle, devices))
            payload = {"target": target.key, "attempt_no": int(row["attempt_no"]), "est_start_ts": None,
                       "stdout_path": stdout_path, "stderr_path": stderr_path, "workdir": row["workdir"],
                       "ctrl_dir": row["ctrl_dir"], "injected": [], "warnings": list(notes),
                       "submit_line": launch_line, "hold": False, "array_size": None,
                       "dependencies_resolved": [], "pid": int(pid), "gpu_devices": list(devices),
                       "cuda_visible_devices": visible, "scheduler": "none"}
            self.events.append(conn, "submitted", handle, cluster, pid,
                               f"{handle} started on {cluster} as pid {pid}"
                               + (f" on GPU {visible}" if visible else " (no GPU)"),
                               payload, ts=now_ts, state=JobState.RUNNING)
            self.events.append(conn, "started", handle, cluster, pid,
                               f"{handle} running on {node}" + (f" (GPU {visible})" if visible else ""),
                               {"node": node, "wait_s": 0, "pid": int(pid), "gpu_devices": list(devices)},
                               ts=now_ts, state=JobState.RUNNING)
        await self.store.write(fn)
        if submitter is not None:
            submitter.phase[handle] = "running"
        await self._kick(cluster)

    # -- stop ----------------------------------------------------------------------------------------------

    async def cancel(self, handle: str, *, reason: str | None = None, hard: bool = False) -> dict[str, Any]:
        """Signal a running host job (design section 14.5); ``hard`` skips the grace and sends KILL."""
        row = await self.store.read(lambda c: self.store.get_job(c, handle))
        if row is None:
            raise err("E_UNKNOWN_ID", f"no job {handle!r}")
        pid = row.get("slurm_id")
        if not pid:
            return {"ok": True, "gone": True, "why": "nothing was started yet"}
        client = self._client(row["cluster"])
        if hard:
            return await client.reap(pid)
        return await client.signal_job(row.get("ctrl_dir") or ".", pid, "TERM", mark_cancel=True)

    async def release_alloc(self, handle: str) -> dict[str, Any]:
        """End an allocation on a machine: the ``release`` file, and the agent exits its own loop (section 14.6)."""
        row = await self.store.read(lambda c: self.store.get_job(c, handle))
        if row is None:
            raise err("E_UNKNOWN_ID", f"no allocation {handle!r}")
        client = self._client(row["cluster"])
        return await client.release_agent(row.get("ctrl_dir") or ".", row.get("slurm_id") or None)

    async def _kick(self, cluster: str) -> None:
        mon = self.service.components.get("monitor")
        kick = getattr(mon, "kick", None)
        if callable(kick):
            try:
                res = kick(cluster)
                if hasattr(res, "__await__"):
                    await res
            except Exception as e:                     # a Monitor bug must never fail a launch
                log.warning("monitor kick failed: %s", e)


_SLURM_FIELD_RE = re.compile(r"%+[0-9]*([jJAaNnst%])")


def _expand(pattern: str | None, ctrl_dir: str, default: str | None, *, name: str = "", user: str = "",
            stem: str = "out") -> str | None:
    """Output paths for a machine (design section 14.4).

    A machine has no job id, so the pattern cannot be expanded the way ``sbatch`` expands it -- and the pid is
    not known until after the launch, which is itself what needs the path. What *is* known is substituted
    (``%x`` the job name, ``%u`` the user); the id-dependent fields (``%j %J %A %a %N %n %s %t``) are dropped,
    and a trailing separator left behind goes with them, so ``slurm-%j.out`` becomes ``slurm.out``. A pattern
    that was nothing but those fields would leave a dotfile (``%A_%a.out`` -> ``.out``), so the handle is used
    as the name instead. With no pattern at all, ``default`` names a file inside the ctrl dir.
    """
    if not pattern:
        return f"{ctrl_dir}/{default}" if default else None
    cleaned = pattern.replace("%x", name or stem).replace("%u", user) if ("%x" in pattern or "%u" in pattern) \
        else pattern
    cleaned = _SLURM_FIELD_RE.sub("", cleaned)
    # Tidy up what the removed fields left behind: "train_%j.out" -> "train.out", "node-%N-%t.log" ->
    # "node.log". Separators collapse, then any run of them before a ".", a "/" or the end goes away.
    cleaned = re.sub(r"[-_]{2,}", lambda m: m.group(0)[0], cleaned)
    cleaned = re.sub(r"[-_]+(?=[./]|$)", "", cleaned).replace("..", ".")
    cleaned = cleaned.rstrip("-_.") or stem
    head, _, tail = cleaned.rpartition("/")
    if not tail or tail.startswith("."):     # nothing of the name survived: use the handle
        cleaned = f"{head}/{stem}{tail}" if head else f"{stem}{tail}"
    if not cleaned.endswith((".out", ".err", ".log", ".txt")):
        cleaned += ".out"
    # "/x", "$HOME/x" and "~/x" are all already rooted; only a genuinely relative pattern goes under the ctrl
    # dir. Prefixing a "$HOME"-rooted one produced "<ctrl>/$HOME/..." (measured on drc, 2026-09-12).
    return cleaned if cleaned.startswith(("/", "$", "~")) else f"{ctrl_dir}/{cleaned}"


def _spec_warnings(spec: JobSpec, caps: Mapping[str, Any]) -> list[str]:
    """What a machine cannot honour about a spec that a cluster would (reported, never fatal)."""
    out: list[str] = []
    tools = caps.get("tools") or {}
    if spec.array:
        out.append("array specs have no meaning on a machine with no scheduler: the job runs once")
    if spec.on_timeout == "requeue":
        out.append("on_timeout='requeue' needs a scheduler; at the time limit the job is stopped and reported "
                   "TIMEOUT, not requeued")
    if spec.resources.nodes and int(spec.resources.nodes) > 1:
        out.append(f"resources.nodes={spec.resources.nodes} ignored: a machine is one node")
    if spec.depends_on:
        out.append("depends_on is not enforced on a machine: submit the dependent job when this one is done")
    if spec.resources.gpus and not (caps.get("gpus") or []):
        out.append("the machine reports no GPUs, so CUDA_VISIBLE_DEVICES is empty")
    if not tools.get("setsid", True):
        out.append("setsid is missing, so the payload shares this process group: a cancel signals the wrapper "
                   "and the wrapper forwards it, but a stray grandchild may survive")
    return out


__all__ = ["HostRunner", "host_target", "RUN_SCRIPT", "NO_DEVICES"]
