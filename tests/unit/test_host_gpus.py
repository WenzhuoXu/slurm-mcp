"""Unit tests for slurm_mcp.host.gpus (design section 14.7): who gets which device, and why not.

Nothing on a plain machine enforces device ownership, so these rules are etiquette. What matters is that a
refusal always names the occupant -- the message is the whole value of the feature when a shared lab box is
full -- and that slurm-mcp never hands out a device another user is visibly using.
"""
from __future__ import annotations

from pathlib import Path

from slurm_mcp.host import gpus as G
from slurm_mcp.host import parse as P

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "drc"


def devices(gpu_file: str = "gpu.out", app_file: str = "gpu_apps.out") -> list[dict]:
    def lines(name: str) -> list[str]:
        return [l for l in (FIXTURES / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    return P.gpus_with_procs(P.parse_gpus(lines(gpu_file)), P.parse_gpu_procs(lines(app_file)),
                             P.parse_ps(lines("ps.out")))


# -- occupancy --------------------------------------------------------------------------------------

def test_an_idle_device_is_free_even_with_a_console_on_it():
    idle = devices()
    assert all(G.occupancy(g) is None for g in idle)
    # device 3 holds 276 MiB for a console: under the threshold, so still usable for compute
    assert idle[3]["mem_used_mb"] == 280 and G.occupancy(idle[3]) is None


def test_another_users_process_names_them():
    busy = devices("gpu_busy.out", "gpu_apps_busy.out")
    why = G.occupancy(busy[1])
    assert why and "chaneuis" in why and "python" in why and "17.0 GB" in why


def test_unattributed_memory_and_utilisation_still_count_as_busy():
    gpu = {"index": 0, "mem_used_mb": 8192.0, "util_pct": 0.0, "processes": []}
    assert "8.0 GB of memory in use" in G.occupancy(gpu)      # MiB -> GB
    assert "98% utilised" in G.occupancy({"index": 0, "mem_used_mb": 10.0, "util_pct": 98.0, "processes": []})


def test_prohibited_compute_mode_is_not_available():
    gpu = {"index": 0, "mem_used_mb": 0.0, "util_pct": 0.0, "compute_mode": "Prohibited", "processes": []}
    assert "Prohibited" in G.occupancy(gpu)


def test_our_own_processes_do_not_make_a_device_look_busy_to_us():
    gpu = {"index": 0, "mem_used_mb": 9000.0, "util_pct": 90.0,
           "processes": [{"pid": 42, "user": "me", "used_mb": 9000, "command": "python train.py"}]}
    assert G.occupancy(gpu) is not None                      # someone is on it
    assert G.occupancy(gpu, mine=[42]) is not None            # still busy: the memory is real
    empty = {"index": 1, "mem_used_mb": 10.0, "util_pct": 0.0,
             "processes": [{"pid": 42, "user": "me", "used_mb": None, "command": "python"}]}
    assert G.occupancy(empty, mine=[42]) is None              # only our own process, nothing resident


def test_min_free_mb_rejects_a_device_that_is_too_small():
    gpu = {"index": 0, "mem_used_mb": 10.0, "mem_free_mb": 4000.0, "util_pct": 0.0, "processes": []}
    assert G.occupancy(gpu, min_free_mb=8000) and "less than" in G.occupancy(gpu, min_free_mb=8000)
    assert G.occupancy(gpu, min_free_mb=2000) is None


# -- selection --------------------------------------------------------------------------------------

def test_select_picks_the_emptiest_lowest_numbered_devices():
    sel = G.select(devices(), 2)
    assert sel.devices == [0, 1] and sel.enough and sel.visible_devices == "0,1"
    assert sel.summary() == "GPU 0,1 of 4"


def test_select_avoids_the_busy_ones_and_explains_each():
    sel = G.select(devices("gpu_busy.out", "gpu_apps_busy.out"), 3)
    assert sel.devices == [0, 3] and not sel.enough
    assert set(sel.why_not) == {1, 2}
    assert "chaneuis" in sel.blockers()
    assert "only 2 of the 3 GPUs asked for are free" in sel.summary()


def test_select_honours_gpus_exclude_and_held_devices():
    sel = G.select(devices(), 2, exclude=[0], held={1: "a5"})
    assert sel.devices == [2, 3]
    assert "gpus_exclude" in sel.why_not[0] and sel.why_not[1] == "is held by a5"


def test_select_honours_the_max_gpus_etiquette_cap():
    sel = G.select(devices(), 2, max_gpus=2, held={0: "a5"})
    assert sel.devices == [1] and not sel.enough
    assert "max_gpus=2" in sel.cap_note and "already held by a5" in sel.cap_note
    assert "max_gpus=2" in sel.blockers()


def test_select_filters_by_gpu_type():
    assert G.select(devices(), 1, gpu_types=["rtx 4000"]).devices == [0]
    wrong = G.select(devices(), 1, gpu_types=["a100"])
    assert wrong.devices == [] and not wrong.enough
    assert "not a100" in wrong.why_not[0]


def test_zero_gpus_is_satisfied_without_taking_anything():
    sel = G.select(devices(), 0)
    assert sel.devices == [] and sel.enough and sel.visible_devices == ""
    assert sel.summary() == "no GPU requested"


def test_a_machine_with_no_devices_refuses_clearly():
    sel = G.select([], 1)
    assert not sel.enough and "no devices at all" in sel.blockers()


def test_matches_type_is_case_insensitive_substring():
    gpu = {"name": "NVIDIA RTX 4000 Ada Generation"}
    assert G.matches_type(gpu, None) and G.matches_type(gpu, ["ada"]) and G.matches_type(gpu, ["RTX 4000"])
    assert not G.matches_type(gpu, ["h100"])
    assert not G.matches_type({"name": None}, ["a100"])


# -- the claim ledger -------------------------------------------------------------------------------

def test_claims_round_trip_and_first_claimant_wins():
    claims = G.with_claim({}, "j1", [2, 0])
    assert claims == {"j1": [0, 2]}
    claims = G.with_claim(claims, "a3", [3])
    assert G.claims_to_held(claims) == {0: "j1", 2: "j1", 3: "a3"}
    assert G.claims_to_held(G.with_claim(claims, "j9", [0])) [0] == "j1"
    assert G.without_claim(claims, "j1") == {"a3": [3]}


def test_a_claim_for_a_job_that_is_no_longer_live_is_dropped():
    claims = {"j1": [0], "j2": [1], "a3": []}
    assert G.live_only(claims, ["j2", "a3"]) == {"j2": [1], "a3": []}
    assert G.live_only(claims, []) == {}


def test_held_devices_reads_rows_with_gpu_devices():
    rows = [{"handle": "j1", "gpu_devices": [0, 1]}, {"handle": "j2"}, {"handle": "j3", "gpu_devices": ["2"]}]
    assert G.held_devices(rows) == {0: "j1", 1: "j1", 2: "j3"}


def test_describe_counts_what_is_free():
    assert G.describe(devices()) == "4/4 GPUs free"
    assert G.describe(devices(), held={0: "j1"}) == "3/4 GPUs free (0 busy)"
    assert G.describe(devices("gpu_busy.out", "gpu_apps_busy.out")) == "2/4 GPUs free (1,2 busy)"
    assert G.describe([]) == "no GPUs"


def test_devices_key_is_per_machine():
    assert G.devices_key("drc") == "host_devices.drc"
