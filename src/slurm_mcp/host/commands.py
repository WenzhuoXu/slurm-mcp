"""Exact remote command strings for a machine with no scheduler (design section 14.2/14.3).

Pure functions, same framing as :mod:`slurm_mcp.slurm.commands`: ``::SECTION`` / ``::RC n`` / ``::END`` lines
that :func:`slurm_mcp.slurm.parse.parse_sections` understands, so the section plumbing, the file sections and
the clock rule are shared rather than reimplemented.

Two rules shape every probe here. Nothing may be assumed to exist: a machine without ``nvidia-smi`` is a
legitimate CPU host, so every section is optional and an empty one means "not available", never an error. And
nothing may cost more than it has to: one composite exec per tick, no per-job process, the same
``::FILES``/``::CMDS`` sections the SLURM tick uses.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..slurm.commands import (
    MAX_CMD_BYTES, _cmds_lines, _files_lines, _get, command_bytes, du_section, effective_control_root, home_token,
    needs_split, path_quote, rc_echo, section_echo, shell_quote,
)

PREAMBLE = "export LC_ALL=C"

# Tools worth knowing about on a plain machine. `setsid` decides whether a payload gets its own process group,
# `nvidia-smi` whether the machine has GPUs at all, `timeout`/`nohup` whether the launch path is available.
TOOLS: tuple[str, ...] = ("nvidia-smi", "nvcc", "bash", "nohup", "setsid", "timeout", "tar", "stat", "ps",
                          "pkill", "flock", "rsync", "jq", "sha256sum", "python3", "conda", "uv", "module",
                          "docker", "apptainer", "singularity", "tmux", "git", "free", "uptime", "who")

# nvidia-smi's CSV is the only stable machine interface it has. `name` goes LAST in both queries because a
# field that may contain a comma (a GPU name, a process path) would otherwise break every field after it --
# the parsers split with a bounded maxsplit and keep the remainder verbatim.
GPU_FIELDS: tuple[str, ...] = ("index", "uuid", "memory.total", "memory.used", "utilization.gpu",
                               "temperature.gpu", "power.draw", "compute_mode", "persistence_mode",
                               "driver_version", "name")
APP_FIELDS: tuple[str, ...] = ("pid", "used_memory", "gpu_uuid", "process_name")
PS_FORMAT = "pid=,user=,etimes=,args="
NVIDIA_SMI_TIMEOUT_S = 10          # a wedged driver must not hold a tick open
PS_MAX_ROWS = 400


def gpu_query() -> str:
    """``nvidia-smi --query-gpu`` as the probe runs it (empty output when there is no NVIDIA driver)."""
    return f"nvidia-smi --query-gpu={','.join(GPU_FIELDS)} --format=csv,noheader,nounits"


def app_query() -> str:
    """``nvidia-smi --query-compute-apps``: which pids hold device memory right now."""
    return f"nvidia-smi --query-compute-apps={','.join(APP_FIELDS)} --format=csv,noheader,nounits"


def guarded(command: str, timeout_s: int = NVIDIA_SMI_TIMEOUT_S) -> str:
    """Run ``command`` under ``timeout`` when it exists, so a hung driver or NFS mount cannot stall a tick."""
    return f"if command -v timeout >/dev/null 2>&1; then timeout {timeout_s} {command}; else {command}; fi"


def gpu_lines() -> list[str]:
    """The ``::GPU`` / ``::GPUPROC`` / ``::PS`` sections (all three tolerate a machine with no GPU)."""
    return [
        f"echo '::GPU'; {guarded(gpu_query())} 2>/dev/null; {rc_echo()}",
        f"echo '::GPUPROC'; {guarded(app_query())} 2>/dev/null",
        # `ps -eo` is procps; MSYS and BusyBox ps reject it. A failure here costs the owner's name on a GPU
        # process and nothing else, so it is never fatal.
        f"echo '::PS'; ps -eo {PS_FORMAT} 2>/dev/null | head -{PS_MAX_ROWS}",
    ]


def env_line() -> str:
    """``::ENV`` in the same field order as the SLURM probe, so :func:`slurm.parse.parse_env` is shared.

    ``hostname -f`` falls back to plain ``hostname``: BusyBox and MSYS reject the flag, and a machine with no
    fully qualified name is still a machine. ``id -gn`` may print a bare gid when the group has no name entry,
    which the group checks already tolerate.
    """
    return ("echo '::ENV'; echo \"$HOME|$USER|$(hostname -f 2>/dev/null || hostname 2>/dev/null)|${PROJECT:-}|"
            "${SCRATCH:-}|${LOCAL:-}|$(date +%s)|$(date +%z)|$(id -gn 2>/dev/null)|$(id -Gn 2>/dev/null)\"")


def discovery(profile: Any) -> str:
    """The host bootstrap probe (design section 14.2): one exec, every section optional.

    ``profile`` is a ``ClusterProfile`` or a dict with ``remote_root``, ``control_root`` and ``quota_paths``.
    """
    remote_root = _get(profile, "remote_root")
    control_root = effective_control_root(profile)
    quota_paths = list(_get(profile, "quota_paths", None) or [])
    df_paths = ['"$HOME"']
    if remote_root:
        df_paths.append(path_quote(str(remote_root)))
    df_paths.append(path_quote(control_root))
    df_paths += [path_quote(str(p)) for p in quota_paths]
    limit_paths = [path_quote(home_token(str(p))) for p in (_get(profile, "quota_limits", None) or {})]
    df_paths += [p for p in limit_paths if p not in df_paths]
    lines = [
        PREAMBLE,
        env_line(),
        # /etc/os-release is the only portable distro name; uname covers the rest.
        "echo '::OS'; printf '%s|%s|%s|' \"$(uname -s)\" \"$(uname -r)\" \"$(uname -m)\"; "
        "( . /etc/os-release 2>/dev/null; printf '%s\\n' \"${PRETTY_NAME:-}\" )",
        # /proc is read directly: `nproc` exists almost everywhere, `lscpu`, `free` and `uptime` do not.
        "echo '::CPU'; printf '%s|' \"$(nproc 2>/dev/null)\"; "
        "sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo 2>/dev/null | head -1",
        "echo '::MEM'; awk '/^(MemTotal|MemAvailable|SwapTotal|SwapFree):/ {printf \"%s=%s\\n\", $1, $2}' "
        "/proc/meminfo 2>/dev/null",
        "echo '::LOAD'; cat /proc/loadavg 2>/dev/null; cat /proc/uptime 2>/dev/null",
        *gpu_lines(),
        # The toolkit the user's code will link against, and where it lives. Every field is printed with its own
        # newline: `printf 'nvcc|'` followed by a command that prints nothing (no nvcc on PATH -- drc, measured
        # 2026-09-12) left the next field on the same line, and "nvcc|home|" parsed as version "home|".
        "echo '::CUDA'; printf 'nvcc|%s\\n' \"$(nvcc --version 2>/dev/null | "
        "sed -n 's/.*release \\([0-9.]*\\).*/\\1/p' | head -1)\"; "
        "printf 'home|%s\\n' \"${CUDA_HOME:-${CUDA_PATH:-}}\"; "
        "for d in /usr/local/cuda*; do [ -d \"$d\" ] && printf 'toolkit|%s\\n' \"$d\"; done",
        f"echo '::TOOLS'; for t in {' '.join(TOOLS)}; do printf '%s=' \"$t\"; "
        "command -v \"$t\" >/dev/null 2>&1 && echo 1 || echo 0; done",
        f"echo '::DF'; for p in {' '.join(df_paths)}; do [ -n \"$p\" ] && [ -d \"$p\" ] && "
        "df -Pk \"$p\" 2>/dev/null | tail -n +2 | sed \"s|\\$| $p|\"; done",
        *([du_section(limit_paths)] if limit_paths else []),
        # Who else is on the machine: etiquette on a shared box needs a name, not just a load average.
        "echo '::WHO'; who 2>/dev/null | head -20",
        f"echo '::HELPER'; cat {path_quote(control_root + '/bin/VERSION')} 2>/dev/null",
        "echo '::END'",
    ]
    return "\n".join(lines)


def snapshot() -> str:
    """The load snapshot (design section 14.3): devices, their processes and the machine's load."""
    return "\n".join([
        PREAMBLE,
        'echo "::NOW $(date +%s) $(hostname -s)"',
        *gpu_lines(),
        "echo '::LOAD'; cat /proc/loadavg 2>/dev/null; cat /proc/uptime 2>/dev/null",
        "echo '::MEM'; awk '/^(MemTotal|MemAvailable):/ {printf \"%s=%s\\n\", $1, $2}' /proc/meminfo 2>/dev/null",
        "echo '::END'",
    ])


def pids_lines(pids: Sequence[object]) -> str:
    """``::PIDS`` liveness: ``kill -0`` is a shell builtin, so this works where ``ps -o`` does not."""
    if not pids:
        return section_echo("PIDS")
    ids = " ".join(str(int(p)) for p in pids)
    return (f"echo '::PIDS'; for p in {ids}; do if kill -0 \"$p\" 2>/dev/null; then printf '%s|alive\\n' \"$p\"; "
            "else printf '%s|gone\\n' \"$p\"; fi; done")


def host_files_lines(ctrl_dirs: Sequence[str]) -> str:
    """``::FILES`` for a host: the SLURM section plus ``pid`` (a machine's job id is a pid)."""
    base = _files_lines(ctrl_dirs)
    if not ctrl_dirs:
        return base
    dirs = " ".join(path_quote(d) for d in ctrl_dirs)
    return (base + f"; for d in {dirs}; do [ -f \"$d/pid\" ] && printf '%s|pid|%s\\n' \"$d\" "
                   "\"$(head -c 32 \"$d/pid\" | tr '\\n\\r|' '   ')\"; done")


def tick(pids: Sequence[object], ctrl_dirs: Sequence[str] = (), rc_paths: Sequence[str] = (),
         *, gpus: bool = True, limit: int = MAX_CMD_BYTES) -> list[str]:
    """One host monitor tick as one or more exec strings (design section 14.3).

    Sections: ``::NOW``, ``::PIDS`` (tracked pids alive/gone), ``::FILES`` (``status.json``/``heartbeat``/
    ``pid``/``progress.json`` per ctrl dir -- the same section the SLURM tick reads), ``::CMDS`` (allocation
    command rc files), and ``::GPU``/``::GPUPROC``/``::PS`` when ``gpus`` is set. An oversized tick moves the
    file sections into further execs exactly as the SLURM tick does; the first exec always carries ``::NOW``
    and the liveness section.
    """
    head = [PREAMBLE, 'echo "::NOW $(date +%s) $(hostname -s)"', pids_lines(list(pids))]
    tail = gpu_lines() if gpus else []
    end = "echo '::END'"
    files = [host_files_lines(list(ctrl_dirs)), _cmds_lines(list(rc_paths))]
    full = "\n".join(head + files + tail + [end])
    if not needs_split(full, limit):
        return [full]
    return ["\n".join(head + tail + [end])] + _pack_file_sections(list(ctrl_dirs), list(rc_paths), limit)


def _pack_file_sections(ctrl_dirs: list[str], rc_paths: list[str], limit: int) -> list[str]:
    """Greedily pack the ``::FILES``/``::CMDS`` items into execs of at most ``limit`` bytes."""
    units: list[tuple[str, str]] = [("dir", d) for d in ctrl_dirs] + [("rc", p) for p in rc_paths]

    def render(batch: list[tuple[str, str]]) -> str:
        dirs = [v for k, v in batch if k == "dir"]
        paths = [v for k, v in batch if k == "rc"]
        return "\n".join([PREAMBLE, host_files_lines(dirs), _cmds_lines(paths), "echo '::END'"])

    out: list[str] = []
    batch: list[tuple[str, str]] = []
    for unit in units:
        if batch and needs_split(render(batch + [unit]), limit):
            out.append(render(batch))
            batch = []
        batch.append(unit)
    if batch or not out:
        out.append(render(batch))
    return out


# -- launch / signal -------------------------------------------------------------------------------

def launch(bin_dir: str, ctrl_dir: str, token: str, run_script: str, *, stdout: str | None = None,
           stderr: str | None = None) -> str:
    """``host-launch.sh`` invocation (design section 14.4): prints ``PID <pid>`` or ``ERR <rc>``, exits 0."""
    env = []
    if stdout:
        env.append(f"SLURM_MCP_STDOUT={path_quote(stdout)}")
    if stderr:
        env.append(f"SLURM_MCP_STDERR={path_quote(stderr)}")
    exports = ("export " + " ".join(env) + "; ") if env else ""
    helper = path_quote(f"{bin_dir.rstrip('/')}/host-launch.sh")
    return (f"{PREAMBLE}; {exports}bash {helper} {path_quote(ctrl_dir)} {shell_quote(token)} -- "
            f"{path_quote(run_script)}")


def signal_job(ctrl_dir: str, pid: object, signal: str = "TERM", *, mark_cancel: bool = True) -> str:
    """Signal a host job the way ``scancel`` signals a SLURM job (design section 14.5).

    ``cancel.requested`` is written **before** the signal because ``wrap.sh`` reads that file to tell a cancel
    from a time limit; the signal goes to the payload's process group when it has one (``setsid``) and to the
    wrapper otherwise -- ``wrap.sh`` forwards it to the payload either way.
    """
    p = int(pid)
    mark = f"touch {path_quote(ctrl_dir.rstrip('/') + '/cancel.requested')} 2>/dev/null; " if mark_cancel else ""
    sig = shell_quote(signal)
    return (f"{PREAMBLE}; {mark}"
            f"if kill -0 {p} 2>/dev/null; then kill -s {sig} -- -{p} 2>/dev/null || kill -s {sig} {p} 2>/dev/null; "
            f"echo '::SIGNALLED'; else echo '::GONE'; fi")


def release_alloc(ctrl_dir: str, pid: object | None = None) -> str:
    """Ask an allocation agent to exit (``release`` file), then report whether it is still alive (section 14.6)."""
    rel = path_quote(ctrl_dir.rstrip("/") + "/release")
    out = f"{PREAMBLE}; : > {rel} 2>/dev/null; echo '::RELEASED'"
    if pid is not None:
        p = int(pid)
        out += f"; if kill -0 {p} 2>/dev/null; then echo '::ALIVE'; else echo '::GONE'; fi"
    return out


def reap(pid: object) -> str:
    """SIGKILL the process group of a job that ignored TERM (section 14.5 cancel grace)."""
    p = int(pid)
    return f"{PREAMBLE}; kill -s KILL -- -{p} 2>/dev/null || kill -s KILL {p} 2>/dev/null; echo '::REAPED'"


__all__ = ["PREAMBLE", "TOOLS", "GPU_FIELDS", "APP_FIELDS", "PS_FORMAT", "PS_MAX_ROWS", "NVIDIA_SMI_TIMEOUT_S",
           "gpu_query", "app_query", "guarded", "gpu_lines", "env_line", "discovery", "snapshot", "tick",
           "pids_lines", "host_files_lines", "launch", "signal_job", "release_alloc", "reap", "command_bytes"]
