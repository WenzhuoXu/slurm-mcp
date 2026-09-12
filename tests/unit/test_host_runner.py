"""Unit tests for the pure parts of slurm_mcp.host.runner (design section 14.4).

The output-path derivation and the spec warnings are where a machine has to say "a cluster would do X, I cannot",
so both are pinned here; the launch pipeline itself is covered end to end in tests/scenario/test_host_e2e.py.
"""
from __future__ import annotations

from slurm_mcp.host import HOST_PARTITION
from slurm_mcp.host.runner import _expand, _spec_warnings, host_target
from slurm_mcp.models import JobSpec, Resources

CTRL = "/home/wxu/work/.slurm-mcp/jobs/j7/a1"


def spec(**kw) -> JobSpec:
    body = {"name": "train", "command": "python train.py",
            "resources": Resources(time="01:00:00", gpus=1)}
    body.update(kw)
    return JobSpec(**body)


def test_host_target_is_one_pseudo_partition():
    t = host_target("drc")
    assert t.cluster == "drc" and t.partitions == [HOST_PARTITION] and t.key == "drc:local"


# -- output paths -----------------------------------------------------------------------------------

def test_the_id_fields_a_machine_cannot_know_are_dropped():
    assert _expand("/w/out/slurm-%j.out", CTRL, "stdout") == "/w/out/slurm.out"
    assert _expand("logs/train_%j.out", CTRL, "stdout") == f"{CTRL}/logs/train.out"
    assert _expand("/w/%A_%a.out", CTRL, "stdout", stem="j7") == "/w/j7.out"
    assert _expand("/w/node-%N-%t.log", CTRL, "stdout") == "/w/node.log"


def test_what_is_known_is_substituted():
    assert _expand("/w/%x-%j.err", CTRL, None, name="train", stem="j7") == "/w/train.err"
    assert _expand("/w/%u/%x.out", CTRL, None, name="train", user="wxu") == "/w/wxu/train.out"


def test_a_pattern_that_collapses_entirely_uses_the_handle():
    assert _expand("%j.out", CTRL, "stdout", stem="j7") == f"{CTRL}/j7.out"
    assert _expand("/abs/%j", CTRL, "stdout", stem="j7") == "/abs/j7.out"


def test_no_pattern_falls_back_into_the_ctrl_dir():
    assert _expand(None, CTRL, "stdout") == f"{CTRL}/stdout"
    assert _expand(None, CTRL, None) is None
    assert _expand("", CTRL, "stdout") == f"{CTRL}/stdout"


def test_an_extension_is_always_present_and_relative_paths_land_in_the_ctrl_dir():
    assert _expand("out", CTRL, None) == f"{CTRL}/out.out"
    assert _expand("keep.log", CTRL, None) == f"{CTRL}/keep.log"
    assert _expand("keep.txt", CTRL, None) == f"{CTRL}/keep.txt"


# -- what a machine cannot honour -------------------------------------------------------------------

def test_scheduler_only_spec_fields_are_warned_about():
    caps = {"gpus": [{"index": 0}], "tools": {"setsid": True}}
    warnings = _spec_warnings(spec(array="1-10"), caps)
    assert any("array" in w for w in warnings)
    assert any("requeue" in w for w in _spec_warnings(spec(on_timeout="requeue", child_signal="USR1",
                                                           checkpoint_interval_h=1.0), caps))
    assert any("nodes" in w for w in _spec_warnings(spec(resources=Resources(time="1:00:00", nodes=4)), caps))
    assert any("depends_on" in w for w in _spec_warnings(spec(depends_on=["j1"]), caps))


def test_a_plain_spec_warns_about_nothing():
    caps = {"gpus": [{"index": 0}], "tools": {"setsid": True}}
    assert _spec_warnings(spec(), caps) == []


def test_gpus_asked_for_on_a_machine_with_none_is_warned():
    warnings = _spec_warnings(spec(), {"gpus": [], "tools": {"setsid": True}})
    assert any("no GPUs" in w for w in warnings)


def test_a_missing_setsid_is_warned_because_a_cancel_is_weaker():
    warnings = _spec_warnings(spec(), {"gpus": [{"index": 0}], "tools": {"setsid": False}})
    assert any("setsid" in w and "process group" in w for w in warnings)
