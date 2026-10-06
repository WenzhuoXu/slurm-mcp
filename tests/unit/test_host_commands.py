"""Unit tests for slurm_mcp.host.commands (design section 14.2/14.3): the exact strings a machine is asked.

Pure string tests, like tests/unit/test_commands.py for the SLURM side. What matters here is that every probe is
framed the way ``parse_sections`` expects, that nothing assumes a tool exists, and that a path with a space or a
``$`` survives quoting.
"""
from __future__ import annotations

import re

from slurm_mcp.config import ClusterProfile
from slurm_mcp.host import commands as C

PROFILE = ClusterProfile(name="drc", host="drc.example.edu", user="me", scheduler="none",
                         remote_root="/home/me/work", quota_paths=["/data/shared"])


def sections_of(text: str) -> list[str]:
    """The section headers a probe will print, in order (``::RC``/``::END`` are framing, not sections)."""
    out: list[str] = []
    for name in re.findall(r"::([A-Z][A-Z_]*)", text):
        if name not in ("RC", "END") and name not in out:
            out.append(name)
    return out


def test_discovery_has_every_section_and_ends_with_end():
    text = C.discovery(PROFILE)
    assert text.startswith("export LC_ALL=C\n")
    assert sections_of(text) == ["ENV", "OS", "CPU", "MEM", "LOAD", "GPU", "GPUPROC", "PS", "CUDA", "TOOLS",
                                "DF", "WHO", "HELPER"]
    assert text.rstrip().endswith("echo '::END'")


def test_discovery_queries_the_documented_nvidia_smi_fields():
    text = C.discovery(PROFILE)
    assert "--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw," \
           "compute_mode,persistence_mode,driver_version,name" in text
    assert "--query-compute-apps=pid,used_memory,gpu_uuid,process_name" in text
    assert "--format=csv,noheader,nounits" in text
    # name and process_name come last: a comma inside a value must not shift any other field
    assert C.GPU_FIELDS[-1] == "name" and C.APP_FIELDS[-1] == "process_name"


def test_nothing_is_assumed_to_exist():
    """A machine with no nvidia-smi, no /proc/meminfo and no who is still a machine (section 14.2)."""
    text = C.discovery(PROFILE)
    for fragment in ("nvidia-smi", "/proc/meminfo", "/proc/loadavg", "/proc/cpuinfo", "nvcc", "who", "ps -eo"):
        assert fragment in text
    # every one of those is either guarded by `command -v`, redirected, or ||-defaulted
    for line in text.splitlines():
        if any(t in line for t in ("nvidia-smi", "nvcc", "who ", "ps -eo", "/proc/")):
            assert "2>/dev/null" in line or "command -v" in line or "||" in line, line


def test_discovery_df_covers_home_remote_root_control_root_and_quota_paths():
    text = C.discovery(PROFILE)
    df = next(l for l in text.splitlines() if l.startswith("echo '::DF'"))
    for path in ('"$HOME"', "/home/me/work", "/home/me/work/.slurm-mcp", "/data/shared"):
        assert path in df


def test_discovery_du_section_for_quota_limits_on_a_machine():
    assert "::DU" not in C.discovery(PROFILE)
    limited = ClusterProfile(name="drc", host="drc.example.edu", user="me", scheduler="none",
                             remote_root="/home/me/work", quota_limits={"$HOME": 25})
    text = C.discovery(limited)
    du = next(l for l in text.splitlines() if l.startswith("echo '::DU'"))
    assert '"$HOME"' in du and "du -skx" in du and "timeout 60" in du
    sections = sections_of(text)
    assert sections.index("DU") == sections.index("DF") + 1


def test_discovery_quotes_paths_with_spaces_and_keeps_home_expandable():
    profile = ClusterProfile(name="x", host="h", user="u", scheduler="none",
                             remote_root="/home/me/my work", control_root="$HOME/.slurm-mcp")
    text = C.discovery(profile)
    assert "'/home/me/my work'" in text
    assert '"$HOME/.slurm-mcp/bin/VERSION"' in text        # still expanded by the remote shell


def test_env_line_falls_back_when_hostname_f_is_unsupported():
    line = C.env_line()
    assert "hostname -f 2>/dev/null || hostname" in line
    assert line.count("|") >= 9                            # the 10 fields parse_env expects


def test_tick_sections_and_pid_liveness():
    text = C.tick([4242, 4243], ["/ctrl/j1/a1"], ["/ctrl/a2/a1/cmds/001.rc"])[0]
    assert sections_of(text) == ["NOW", "PIDS", "FILES", "CMDS", "GPU", "GPUPROC", "PS"]
    assert 'for p in 4242 4243; do if kill -0 "$p"' in text       # a builtin, not ps
    assert "/ctrl/j1/a1" in text and "001.rc" in text
    assert "status.json" in text and "heartbeat" in text and "|pid|" in text


def test_tick_without_gpus_skips_the_device_sections():
    text = C.tick([1], [], [], gpus=False)[0]
    assert sections_of(text) == ["NOW", "PIDS", "FILES", "CMDS"]


def test_tick_with_nothing_still_frames_every_section():
    text = C.tick([], [], [])[0]
    assert sections_of(text) == ["NOW", "PIDS", "FILES", "CMDS", "GPU", "GPUPROC", "PS"]


def test_tick_splits_when_the_command_would_be_too_long():
    dirs = [f"/very/long/control/root/jobs/j{i}/a1" for i in range(200)]
    execs = C.tick([1], dirs, [])
    assert len(execs) > 1
    assert all(C.command_bytes(e) <= C.MAX_CMD_BYTES or len(dirs) == 1 for e in execs)
    assert "::NOW" in execs[0] and "::PIDS" in execs[0]
    joined = "\n".join(execs)
    for d in dirs:
        assert d in joined
    assert all(e.rstrip().endswith("echo '::END'") for e in execs)


def test_launch_passes_the_token_and_output_paths():
    text = C.launch("/ctrl/bin/abc123", "/ctrl/j1/a1", "t-deadbeef", "/ctrl/j1/a1/run.sh",
                    stdout="/work/out.log", stderr="/work/err.log")
    assert "host-launch.sh" in text and "/ctrl/j1/a1 t-deadbeef -- /ctrl/j1/a1/run.sh" in text
    assert "SLURM_MCP_STDOUT=/work/out.log" in text and "SLURM_MCP_STDERR=/work/err.log" in text


def test_signal_marks_cancel_before_signalling_and_targets_the_group():
    text = C.signal_job("/ctrl/j1/a1", 4242, "TERM")
    assert text.index("cancel.requested") < text.index("kill -s TERM")   # wrap.sh reads the file to classify
    assert "kill -s TERM -- -4242" in text and "|| kill -s TERM 4242" in text
    assert "::GONE" in text


def test_signal_without_marking_is_a_plain_signal():
    text = C.signal_job("/ctrl/j1/a1", 7, "USR1", mark_cancel=False)
    assert "cancel.requested" not in text and "kill -s USR1 -- -7" in text


def test_release_and_reap():
    assert "/ctrl/a3/a1/release" in C.release_alloc("/ctrl/a3/a1")
    rel = C.release_alloc("/ctrl/a3/a1", 99)
    assert "::ALIVE" in rel and "::GONE" in rel
    assert "kill -s KILL -- -99" in C.reap(99)


def test_snapshot_is_devices_plus_load():
    text = C.snapshot()
    assert sections_of(text) == ["NOW", "GPU", "GPUPROC", "PS", "LOAD", "MEM"]


def test_guarded_falls_back_when_timeout_is_missing():
    text = C.guarded("nvidia-smi -L", 7)
    assert "command -v timeout" in text and "timeout 7 nvidia-smi -L" in text
    assert text.endswith("nvidia-smi -L; fi")
