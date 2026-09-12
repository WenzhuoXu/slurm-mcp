"""Golden tests for slurm_mcp.host.parse (design section 14.2/14.3) against tests/fixtures/drc/.

nvidia-smi is the only interface a machine offers to its GPUs and it has a habit of answering with
``[N/A]``, ``[Not Supported]`` or ``[Insufficient Permissions]`` instead of a number, so every parser here is
total: the tests pin that behaviour rather than assuming a well-behaved driver.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from slurm_mcp.config import ClusterProfile
from slurm_mcp.host import parse as P

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "drc"
PROFILE = ClusterProfile(name="drc", host="drc.lan.local.cmu.edu", user="wxu", scheduler="none")


def lines(name: str) -> list[str]:
    return [l for l in (FIXTURES / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def probe() -> dict:
    return P.parse_sections((FIXTURES / "probe.out").read_text(encoding="utf-8"))


# -- devices ----------------------------------------------------------------------------------------

def test_parse_gpus_on_the_idle_machine():
    gpus = P.parse_gpus(lines("gpu.out"))
    assert [g["index"] for g in gpus] == [0, 1, 2, 3]
    first = gpus[0]
    assert first["name"] == "NVIDIA RTX 4000 Ada Generation"
    assert first["uuid"].startswith("GPU-") and re.fullmatch(r"[\d.]+", first["driver_version"])
    assert first["mem_total_mb"] == 20475 and first["mem_used_mb"] == 15 and first["mem_free_mb"] == 20460
    assert first["util_pct"] == 0 and first["temp_c"] == 41 and first["power_w"] == pytest.approx(12.06)
    assert first["compute_mode"] == "Default" and first["persistence_mode"] == "Enabled"
    # device 3 drives a console: a few hundred MiB resident, still usable for compute
    assert gpus[3]["mem_used_mb"] == 280


def test_parse_gpus_on_the_busy_machine():
    gpus = P.parse_gpus(lines("gpu_busy.out"))
    assert [g["util_pct"] for g in gpus] == [0, 97, 94, 0]
    assert gpus[1]["mem_used_mb"] == 17418 and gpus[1]["mem_free_mb"] == 20475 - 17418


def test_no_driver_is_a_cpu_machine_not_an_error():
    assert P.parse_gpus([]) == []
    assert P.parse_gpus(["NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."]) == []
    assert P.parse_gpu_procs([]) == []


def test_nvidia_smi_non_values_become_none():
    row = ("0, GPU-abc, 20475, [N/A], [Not Supported], [Insufficient Permissions], [N/A], Default, [N/A], "
           "550.127.05, NVIDIA RTX 4000 Ada Generation")
    gpu = P.parse_gpus([row])[0]
    assert gpu["mem_used_mb"] is None and gpu["util_pct"] is None and gpu["temp_c"] is None
    assert gpu["power_w"] is None and gpu["persistence_mode"] is None
    assert gpu["mem_free_mb"] is None                      # cannot be derived from a missing "used"
    assert gpu["mem_total_mb"] == 20475 and gpu["name"].startswith("NVIDIA")


def test_a_comma_in_the_last_field_is_kept():
    """``name``/``process_name`` go last precisely so a comma inside them shifts nothing."""
    gpu = P.parse_gpus(["0, GPU-abc, 1, 2, 3, 4, 5.0, Default, Enabled, 550.1, Tesla V100-SXM2, 32GB"])[0]
    assert gpu["name"] == "Tesla V100-SXM2, 32GB" and gpu["mem_total_mb"] == 1
    proc = P.parse_gpu_procs(["123, 456, GPU-abc, /opt/my apps/bin/python, --flag"])[0]
    assert proc["process_name"] == "/opt/my apps/bin/python, --flag" and proc["used_mb"] == 456


def test_parse_gpu_procs_and_ps_are_joined_by_uuid():
    gpus = P.parse_gpus(lines("gpu_busy.out"))
    procs = P.parse_gpu_procs(lines("gpu_apps_busy.out"))
    ps = P.parse_ps(lines("ps.out"))
    joined = P.gpus_with_procs(gpus, procs, ps)
    assert [len(g["processes"]) for g in joined] == [0, 1, 1, 0]
    entry = joined[1]["processes"][0]
    assert entry["pid"] == 318244 and entry["user"] == "chaneuis" and entry["used_mb"] == 17408
    assert "train.py" in entry["command"] and entry["elapsed_s"] == 8123
    # the driver would not account the second context, and that is not an error
    assert joined[2]["processes"][0]["used_mb"] is None


def test_a_process_on_an_unknown_device_is_kept_not_dropped():
    gpus = P.parse_gpus(lines("gpu.out"))
    joined = P.gpus_with_procs(gpus, [{"pid": 7, "used_mb": 1, "gpu_uuid": "GPU-not-here", "process_name": "x"}], {})
    assert joined[0]["orphan_processes"][0]["pid"] == 7


def test_parse_ps_tolerates_a_ps_that_refuses_the_format():
    assert P.parse_ps([]) == {}
    assert P.parse_ps(["ps: unknown option -- o", "Try 'ps --help' for more information."]) == {}


def test_parse_pids():
    assert P.parse_pids(["4242|alive", "4243|gone", "junk"]) == {4242: True, 4243: False}


# -- the machine ------------------------------------------------------------------------------------

def test_parse_os_cpu_mem_load_cuda_who():
    s = probe()
    assert P.parse_os(s["OS"][0]) == {"kernel": "Linux", "release": "6.8.0-138-generic", "arch": "x86_64",
                                      "distro": "Ubuntu 22.04.5 LTS"}
    cpu = P.parse_cpu(s["CPU"][0])
    assert cpu["count"] == 24 and "Xeon" in cpu["model"]
    mem = P.parse_mem(s["MEM"][0])
    # the real probe prints the /proc/meminfo keys with their colon ("MemTotal:=...") -- the parser strips it
    assert mem["total_kb"] == 97958332 and mem["available_kb"] and mem["swap_total_kb"] == 2097148
    load = P.parse_load(s["LOAD"][0])
    assert all(isinstance(load[k], float) for k in ("load_1", "load_5", "load_15"))
    assert load["procs_running"] and load["procs_total"] and load["uptime_s"] > 0
    # nvcc is NOT installed on this machine although five toolkit directories are: the collision of those two
    # fields on one line is what "nvcc|home|" looked like before the probe printed each with its own newline
    cuda = P.parse_cuda(s["CUDA"][0])
    assert cuda["nvcc"] is None and cuda["home"] is None
    assert cuda["toolkits"][0] == "/usr/local/cuda" and "/usr/local/cuda-13.2" in cuda["toolkits"]
    who = P.parse_who(s["WHO"][0])
    assert who and who[0]["user"] == "chaneuis" and who[0]["tty"] == "pts/0"


def test_missing_sections_parse_to_empty_not_error():
    assert P.parse_os([]) == {} and P.parse_cpu([]) == {} and P.parse_mem([]) == {}
    assert P.parse_load([]) == {} and P.parse_who([]) == []
    assert P.parse_cuda([]) == {"nvcc": None, "home": None, "toolkits": []}


def test_parse_discovery_carries_the_shared_caps_keys():
    caps = P.parse_discovery(probe(), PROFILE, cluster="drc")
    assert caps["scheduler"] == "none" and caps["cluster"] == "drc"
    assert caps["home"] == "/home/wxu" and caps["user"] == "wxu"
    # `hostname -f` on this machine answers with its short name, not an FQDN; that is fine and recorded as is
    assert caps["hostname"] == "drc-Precision-7960-Tower"
    assert caps["groups"] == ["wxu", "users"]
    assert caps["remote_now"] > 1_700_000_000 and caps["tz_offset_s"] == -14400 and caps["epoch_format"] is True
    assert caps["control_root"] == "/home/wxu/.slurm-mcp"    # no remote_root in this profile
    assert caps["cmd_timeout_s"] == 120
    assert caps["gpu_count"] == 4 and re.fullmatch(r"[\d.]+", caps["driver_version"])
    assert caps["tools"]["nvidia-smi"] is True and caps["tools"]["setsid"] is True
    assert caps["tools"]["module"] is False and caps["tools"]["nvcc"] is False
    assert caps["helper_sha8"] is None


def test_parse_discovery_keeps_a_machine_out_of_placement():
    """The empty ``partitions`` map is what makes the placer generate no candidates (section 14.8)."""
    caps = P.parse_discovery(probe(), PROFILE, cluster="drc")
    assert caps["partitions"] == {} and caps["sinfo"] == {}
    assert caps["su_balance"] is None and caps["charges"] is False
    assert caps["qos"] == [] and caps["reservations"] == [] and caps["slurm_version"] is None
    assert caps["pending_cap"] is None and caps["squeue_O_zero"] is False


def test_parse_discovery_labels_the_filesystems():
    caps = P.parse_discovery(probe(), PROFILE, cluster="drc")
    by_path = {r["path"]: r for r in caps["df"]}
    # one filesystem, 91 % full at capture: $HOME and the control root are the same volume on this machine
    assert by_path["/home/wxu"]["role"] == "home" and by_path["/home/wxu"]["used_pct"] == 91
    assert by_path["/home/wxu/.slurm-mcp"]["role"] == "control_root"


def test_parse_snapshot():
    snap = P.parse_snapshot(P.parse_sections((FIXTURES / "snapshot.out").read_text(encoding="utf-8")))
    assert snap["ts"] > 1_700_000_000 and snap["host"] == "drc-Precision-7960-Tower"
    assert len(snap["gpus"]) == 4 and isinstance(snap["load"]["load_1"], float)
    assert snap["mem"]["total_kb"] == 97958332


# -- the launcher reply -----------------------------------------------------------------------------

def test_parse_launch_ok_err_and_ambiguous():
    assert P.parse_launch("PID 318244\n") == {"status": "ok", "pid": 318244, "rc": None, "stderr": ""}
    assert P.parse_launch("PID 99\nalready launched\n")["stderr"] == "already launched"
    err = P.parse_launch("ERR 3\nlock timeout\n")
    assert err["status"] == "err" and err["rc"] == 3 and err["stderr"] == "lock timeout"
    for text in ("", "bash: line 1: setsid: command not found\n", "PID notanumber\n"):
        out = P.parse_launch(text)
        assert out["status"] == "ambiguous" and out["pid"] is None, text
