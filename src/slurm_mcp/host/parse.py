"""Pure parsers for the host probes (design section 14.2/14.3).

Golden-tested against captured output in ``tests/fixtures/<host>/``. Every parser is total: unknown, missing and
refused values become ``None`` rather than raising, because ``nvidia-smi`` answers with ``[N/A]``,
``[Not Supported]`` or ``[Insufficient Permissions]`` depending on the device, the driver and who is asking --
and a machine with no NVIDIA driver at all answers with nothing, which is a CPU host, not a failure.

Imports nothing from the package except :mod:`slurm_mcp.slurm.parse` (the shared ``::SECTION`` framing).
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..slurm.commands import effective_control_root
# The framing, the control-dir files and the allocation command results are read by exactly the same parsers as
# on a cluster, and re-exported here so ``host.client`` has one parse module to talk to.
from ..slurm.parse import (
    apply_quota_limits, parse_cmds, parse_df, parse_du, parse_env, parse_files, parse_now, parse_sections,
    parse_tools,
)

# What nvidia-smi prints instead of a number. Anything in here (or empty) parses to None.
NOT_A_VALUE = ("[n/a]", "[not supported]", "[insufficient permissions]", "[unknown error]", "n/a", "unknown",
               "", "-")
MIB_PER_GIB = 1024.0
# A machine has no MessageTimeout to derive a command timeout from (design section 2.2), so use the same floor
# the SLURM path falls back to.
DEFAULT_CMD_TIMEOUT_S = 120
# Roles in preference order for a df row, as section 6.1 labels a cluster's filesystems.
DF_ROLE_PREFERENCE = ("home", "remote_root", "project", "control_root", "upload_root")


def _clean(value: str) -> str:
    return value.strip()


def _num(value: str) -> float | None:
    """A CSV number, or None for any of nvidia-smi's non-values."""
    text = _clean(value)
    if text.lower() in NOT_A_VALUE:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _int(value: str) -> int | None:
    n = _num(value)
    return int(n) if n is not None else None


def _text(value: str) -> str | None:
    text = _clean(value)
    return None if text.lower() in NOT_A_VALUE else text


def _split(line: str, count: int) -> list[str] | None:
    """Split a CSV line into exactly ``count`` fields, keeping commas in the last one (GPU names, paths)."""
    parts = line.split(",", count - 1)
    if len(parts) < count:
        return None
    return parts


def parse_gpus(lines: Sequence[str]) -> list[dict[str, Any]]:
    """``::GPU`` (``--query-gpu`` CSV, fields of :data:`host.commands.GPU_FIELDS`) -> one dict per device.

    ``{index, uuid, name, mem_total_mb, mem_used_mb, mem_free_mb, util_pct, temp_c, power_w, compute_mode,
    persistence_mode, driver_version}``. Rows without a numeric index are dropped (that is how a driver error
    message arrives), and the result is sorted by index so device 0 is always first.
    """
    out: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        f = _split(line, 11)
        if f is None:
            continue
        index = _int(f[0])
        if index is None:
            continue
        total, used = _num(f[2]), _num(f[3])
        out.append({
            "index": index,
            "uuid": _text(f[1]),
            "mem_total_mb": total,
            "mem_used_mb": used,
            "mem_free_mb": (total - used) if (total is not None and used is not None) else None,
            "util_pct": _num(f[4]),
            "temp_c": _num(f[5]),
            "power_w": _num(f[6]),
            "compute_mode": _text(f[7]),
            "persistence_mode": _text(f[8]),
            "driver_version": _text(f[9]),
            "name": _text(f[10]),
        })
    out.sort(key=lambda g: g["index"])
    return out


def parse_gpu_procs(lines: Sequence[str]) -> list[dict[str, Any]]:
    """``::GPUPROC`` (``--query-compute-apps`` CSV) -> ``[{pid, used_mb, gpu_uuid, process_name}]``.

    ``used_mb`` is None when the driver refuses per-process memory (common for another user's process, and for
    every process on a consumer card), which is exactly why occupancy is judged from the device's own
    ``mem_used_mb`` and not by summing these rows.
    """
    out: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        f = _split(line, 4)
        if f is None:
            continue
        pid = _int(f[0])
        if pid is None:
            continue
        out.append({"pid": pid, "used_mb": _num(f[1]), "gpu_uuid": _text(f[2]), "process_name": _text(f[3])})
    return out


_PS_RE = re.compile(r"^\s*(\d+)\s+(\S+)\s+(\d+)\s+(.*)$")


def parse_ps(lines: Sequence[str]) -> dict[int, dict[str, Any]]:
    """``::PS`` (``ps -eo pid=,user=,etimes=,args=``) -> ``{pid: {user, elapsed_s, args}}``.

    An empty or unparseable section (BusyBox/MSYS ``ps`` rejects ``-o``) yields ``{}``: GPU processes then show
    without an owner, which is a missing nicety and not an error.
    """
    out: dict[int, dict[str, Any]] = {}
    for line in lines:
        m = _PS_RE.match(line)
        if not m:
            continue
        out[int(m.group(1))] = {"user": m.group(2), "elapsed_s": int(m.group(3)), "args": m.group(4).strip()}
    return out


def parse_pids(lines: Sequence[str]) -> dict[int, bool]:
    """``::PIDS`` lines ``<pid>|alive|gone`` -> ``{pid: alive}``."""
    out: dict[int, bool] = {}
    for line in lines:
        pid, _, state = line.partition("|")
        try:
            out[int(pid.strip())] = state.strip() == "alive"
        except ValueError:
            continue
    return out


def parse_os(lines: Sequence[str]) -> dict[str, Any]:
    """``::OS`` line ``<sysname>|<release>|<machine>|<pretty name>``."""
    for line in lines:
        if "|" not in line:
            continue
        f = (line.split("|") + ["", "", "", ""])[:4]
        return {"kernel": _text(f[0]), "release": _text(f[1]), "arch": _text(f[2]), "distro": _text(f[3])}
    return {}


def parse_cpu(lines: Sequence[str]) -> dict[str, Any]:
    """``::CPU`` line ``<nproc>|<model name>``."""
    for line in lines:
        if "|" not in line:
            continue
        count, _, model = line.partition("|")
        return {"count": _int(count), "model": _text(model)}
    return {}


def parse_mem(lines: Sequence[str]) -> dict[str, Any]:
    """``::MEM`` ``MemTotal=<kB>`` style lines -> ``{total_kb, available_kb, swap_total_kb, swap_free_kb}``."""
    keys = {"MemTotal": "total_kb", "MemAvailable": "available_kb", "SwapTotal": "swap_total_kb",
            "SwapFree": "swap_free_kb"}
    out: dict[str, Any] = {}
    for line in lines:
        name, _, value = line.partition("=")
        key = keys.get(name.strip().rstrip(":"))
        if key:
            out[key] = _int(value)
    return out


def parse_load(lines: Sequence[str]) -> dict[str, Any]:
    """``::LOAD``: ``/proc/loadavg`` then ``/proc/uptime`` -> ``{load_1, load_5, load_15, procs_running,
    procs_total, uptime_s}``."""
    out: dict[str, Any] = {}
    rows = [l for l in lines if l.strip()]
    if rows:
        f = rows[0].split()
        if len(f) >= 3:
            out["load_1"], out["load_5"], out["load_15"] = (_num(f[0]), _num(f[1]), _num(f[2]))
        if len(f) >= 4 and "/" in f[3]:
            running, _, total = f[3].partition("/")
            out["procs_running"], out["procs_total"] = _int(running), _int(total)
    if len(rows) >= 2:
        up = rows[1].split()
        if up:
            out["uptime_s"] = _int(up[0]) if _num(up[0]) is not None else None
    return out


def parse_cuda(lines: Sequence[str]) -> dict[str, Any]:
    """``::CUDA`` ``nvcc|<release>``, ``home|<path>``, ``toolkit|<path>`` lines."""
    out: dict[str, Any] = {"nvcc": None, "home": None, "toolkits": []}
    for line in lines:
        key, _, value = line.partition("|")
        key, value = key.strip(), _text(value)
        if key == "nvcc":
            out["nvcc"] = value
        elif key == "home":
            out["home"] = value
        elif key == "toolkit" and value:
            out["toolkits"].append(value)
    return out


def parse_who(lines: Sequence[str]) -> list[dict[str, Any]]:
    """``::WHO`` (``who``) -> ``[{user, tty, since}]``, deduplicated per (user, tty)."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for line in lines:
        f = line.split(None, 2)
        if len(f) < 2:
            continue
        key = (f[0], f[1])
        if key in seen:
            continue
        seen.add(key)
        out.append({"user": f[0], "tty": f[1], "since": f[2].strip() if len(f) > 2 else None})
    return out


def gpus_with_procs(gpus: Sequence[Mapping[str, Any]], procs: Sequence[Mapping[str, Any]],
                    ps_rows: Mapping[int, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Attach each compute process to its device (by uuid) with the owner's name from ``::PS`` when known.

    The uuid is the join key, not the index: ``--query-compute-apps`` reports ``gpu_uuid`` and nothing else
    that identifies the device, and indices are not stable under ``CUDA_VISIBLE_DEVICES``.
    """
    ps_rows = ps_rows or {}
    by_uuid: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for gpu in gpus:
        row = dict(gpu)
        row["processes"] = []
        out.append(row)
        if row.get("uuid"):
            by_uuid[str(row["uuid"])] = row
    for proc in procs:
        info = ps_rows.get(int(proc["pid"])) or {}
        entry = {"pid": proc["pid"], "used_mb": proc.get("used_mb"), "user": info.get("user"),
                 "elapsed_s": info.get("elapsed_s"),
                 "command": info.get("args") or proc.get("process_name")}
        target = by_uuid.get(str(proc.get("gpu_uuid") or ""))
        if target is not None:
            target["processes"].append(entry)
        elif out:                      # a uuid we did not see as a device: keep it rather than lose the row
            out[0].setdefault("orphan_processes", []).append(entry)
    return out


def df_roles(profile: Any, env: Mapping[str, Any], control_root: str | None) -> dict[str, str]:
    """``{path: role}`` for the ``::DF`` rows, the same roles the cluster probe labels its filesystems with."""
    roles: dict[str, str] = {}
    for p in getattr(profile, "quota_paths", None) or []:
        roles[str(p)] = "upload_root"
    if env.get("project"):
        roles[str(env["project"])] = "project"
    if control_root:
        roles[control_root] = "control_root"
    if getattr(profile, "remote_root", None):
        roles[str(profile.remote_root)] = "remote_root"
    if env.get("home"):
        roles[str(env["home"])] = "home"
    return roles


def parse_discovery(sections: Mapping[str, tuple[list[str], int | None]], profile: Any = None, *,
                    cluster: str | None = None) -> dict[str, Any]:
    """The host bootstrap probe -> the caps dict cached as ``kv.caps.<name>`` (design section 14.2).

    Carries every key a consumer already reads on a SLURM cluster (``home, user, hostname, group, groups,
    remote_now, tz_offset_s, epoch_format, cmd_timeout_s, control_root, tools, df, helper_sha8``) so the
    transfer, file and status paths need no branch; adds the machine ones (``os, cpu, mem, load, gpus,
    gpu_count, driver_version, cuda, who``); and sets the cluster-shaped keys to their empty value.

    ``partitions`` is always ``{}``, and that one line is what keeps a machine out of automatic placement: the
    placer generates candidates by iterating partitions, so a host contributes no targets and is used only
    when it is named.
    """
    def sec(name: str) -> list[str]:
        return list(sections.get(name, ([], None))[0])

    env = parse_env(sec("ENV"))
    home = env.get("home") or None
    croot = effective_control_root(profile) if profile is not None else "$HOME/.slurm-mcp"
    if home:
        croot = croot.replace("${HOME}", home).replace("$HOME", home)
    roles = df_roles(profile, env, croot)
    gpus = parse_gpus(sec("GPU"))
    timeout = getattr(profile, "cmd_timeout_s", None)
    caps: dict[str, Any] = {
        "scheduler": "none",
        "cluster": cluster or getattr(profile, "name", None),
        "env": env,
        "os": parse_os(sec("OS")),
        "cpu": parse_cpu(sec("CPU")),
        "mem": parse_mem(sec("MEM")),
        "load": parse_load(sec("LOAD")),
        "gpus": gpus_with_procs(gpus, parse_gpu_procs(sec("GPUPROC")), parse_ps(sec("PS"))),
        "gpu_count": len(gpus),
        "driver_version": next((g["driver_version"] for g in gpus if g.get("driver_version")), None),
        "cuda": parse_cuda(sec("CUDA")),
        "tools": parse_tools(sec("TOOLS")),
        "who": parse_who(sec("WHO")),
        "df": apply_quota_limits(parse_df(sec("DF"), roles), getattr(profile, "quota_limits", None) or {},
                                 parse_du(sec("DU")), home, roles),
        "control_root": croot,
        "remote_root": getattr(profile, "remote_root", None),
        "cmd_timeout_s": int(timeout) if timeout else DEFAULT_CMD_TIMEOUT_S,
        # `date +%s` is what the probe asks for, so every timestamp here is already epoch seconds.
        "epoch_format": True,
        "nvidia_smi_rc": sections.get("GPU", ([], None))[1],
        # Cluster-shaped keys with nothing behind them on a machine, present so no consumer needs a branch.
        "partitions": {}, "sinfo": {}, "qos": [], "qos_candidates": {}, "qos_for_partition": {},
        "assoc": None, "assocs": [], "default_account": None, "reservations": [], "sshare": [],
        "su_balance": None, "balance": None, "charges": False, "slurm_version": None, "cluster_name": None,
        "squeue_O_zero": False, "pending_cap": None, "pending_cap_part": None, "config": {},
        "rc": {name: sections[name][1] for name in sections if name != "_pre"},
    }
    caps.update({k: v for k, v in env.items()
                 if k in ("home", "user", "hostname", "group", "groups", "project", "scratch", "local",
                          "remote_now", "tz_offset_s")})
    by_role = {r: p for p, r in roles.items()}
    claimed = {path for r in caps["df"] for path in (r.get("paths") or []) if path}
    for row in caps["df"]:
        if row.get("role") is None:
            # mount-point rows take a role by prefix, except for a path that already has a row of its own
            # (a quota_limits split-off such as /home/me)
            mount = str(row.get("mount") or "").rstrip("/")
            mine = set(row.get("paths") or [])
            for role in DF_ROLE_PREFERENCE:
                p = by_role.get(role)
                if p and mount and (p == mount or p.startswith(mount + "/")) and (p not in claimed or p in mine):
                    row["role"] = role
                    break
            else:
                row["role"] = "other"
    helper = [l.strip() for l in sec("HELPER") if l.strip()]
    caps["helper_sha8"] = helper[0] if helper and re.fullmatch(r"[0-9a-f]{8}", helper[0]) else None
    return caps


def parse_snapshot(sections: Mapping[str, tuple[list[str], int | None]]) -> dict[str, Any]:
    """The host load snapshot -> ``{ts, host, gpus, load, mem, rc}`` (design section 14.3)."""
    def sec(name: str) -> list[str]:
        return list(sections.get(name, ([], None))[0])

    now = parse_now(sections)
    gpus = parse_gpus(sec("GPU"))
    return {
        "ts": now[0] if now else None,
        "host": now[1] if now else None,
        "gpus": gpus_with_procs(gpus, parse_gpu_procs(sec("GPUPROC")), parse_ps(sec("PS"))),
        "load": parse_load(sec("LOAD")),
        "mem": parse_mem(sec("MEM")),
        "rc": sections.get("GPU", ([], None))[1],
    }


def parse_launch(stdout: str) -> dict[str, Any]:
    """``host-launch.sh`` output -> ``{status: "ok"|"err"|"ambiguous", pid, rc, stderr}`` (section 14.4).

    Mirrors the contract of ``submit.sh``: the first line is the answer, the rest is diagnostics, and anything
    that is neither ``PID`` nor ``ERR`` is ambiguous -- never a failure, because the payload may well be
    running (design rule 3).
    """
    lines = [l for l in (stdout or "").splitlines()]
    first = lines[0].strip() if lines else ""
    rest = "\n".join(lines[1:]).strip()
    if first.startswith("PID "):
        pid = _int(first[4:])
        if pid is not None and pid > 0:
            return {"status": "ok", "pid": pid, "rc": None, "stderr": rest}
        return {"status": "ambiguous", "pid": None, "rc": None, "stderr": rest or first,
                "error": f"unreadable pid in {first!r}"}
    if first.startswith("ERR"):
        return {"status": "err", "pid": None, "rc": _int(first[3:]) if first[3:].strip() else None,
                "stderr": rest}
    return {"status": "ambiguous", "pid": None, "rc": None, "stderr": rest or first,
            "error": "no PID/ERR line"}


__all__ = ["NOT_A_VALUE", "DEFAULT_CMD_TIMEOUT_S", "DF_ROLE_PREFERENCE", "df_roles", "parse_files",
           "parse_cmds", "parse_gpus", "parse_gpu_procs", "parse_ps", "parse_pids", "parse_os", "parse_cpu",
           "parse_mem", "parse_load", "parse_cuda", "parse_who", "gpus_with_procs", "parse_discovery",
           "parse_snapshot", "parse_launch", "parse_sections"]
