"""A fake ``nvidia-smi`` for the host tests (design section 14.2/14.3).

The real tool is the only interface a machine offers to its GPUs, so the tests need something that answers the
two queries slurm-mcp asks -- ``--query-gpu`` and ``--query-compute-apps`` -- in the documented
``--format=csv,noheader,nounits`` layout, and that a test can drive: mark a device busy, attach a process to it,
take the driver away entirely.

State lives in the JSON file named by ``FAKEHOST_STATE``::

    {"driver": "550.127.05",
     "gpus": [{"index": 0, "uuid": "GPU-...", "name": "NVIDIA RTX 4000 Ada Generation",
               "mem_total": 20475, "mem_used": 10, "util": 0, "temp": 41, "power": 12.12,
               "compute_mode": "Default", "persistence": "Enabled"}],
     "apps": [{"pid": 318244, "used": 17408, "uuid": "GPU-...", "name": "/opt/conda/bin/python"}],
     "fail": null}

``fail`` makes every invocation exit non-zero with that message on stderr (a wedged driver).  Defaults match
drc: four RTX 4000 Ada devices, 20 GB each, idle.
"""
from __future__ import annotations

import json
import os
import sys

DEFAULT_DRIVER = "550.127.05"
DEFAULT_NAME = "NVIDIA RTX 4000 Ada Generation"
UUIDS = ["GPU-1f4c9b2a-7d31-4e58-9a06-2b8c5e7f10d3", "GPU-2a7e6c14-0b82-41df-85c7-9e3d4a6b2f55",
         "GPU-3b91d05f-6c4a-4a17-b2e9-71f8c0d53a6e", "GPU-4c8af237-19e5-4b60-8d31-5a2e9f7b4c08"]


def default_state(n: int = 4) -> dict:
    return {
        "driver": DEFAULT_DRIVER,
        "gpus": [{"index": i, "uuid": UUIDS[i % len(UUIDS)], "name": DEFAULT_NAME, "mem_total": 20475,
                  "mem_used": 10, "util": 0, "temp": 37 + i, "power": 11.0 + i, "compute_mode": "Default",
                  "persistence": "Enabled"} for i in range(n)],
        "apps": [],
        "fail": None,
    }


def load() -> dict:
    path = os.environ.get("FAKEHOST_STATE")
    if not path or not os.path.exists(path):
        return default_state()
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(state: dict) -> None:
    path = os.environ["FAKEHOST_STATE"]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=1)
    os.replace(tmp, path)


def _field(gpu: dict, name: str, driver: str) -> str:
    """One ``--query-gpu`` field, in nvidia-smi's own spelling of "I will not tell you"."""
    table = {
        "index": gpu["index"], "uuid": gpu["uuid"], "name": gpu.get("name", DEFAULT_NAME),
        "memory.total": gpu.get("mem_total", 20475), "memory.used": gpu.get("mem_used", 0),
        "utilization.gpu": gpu.get("util", 0), "temperature.gpu": gpu.get("temp", 40),
        "power.draw": f"{float(gpu.get('power', 12.0)):.2f}", "compute_mode": gpu.get("compute_mode", "Default"),
        "persistence_mode": gpu.get("persistence", "Enabled"), "driver_version": driver,
    }
    value = table.get(name, "[Not Supported]")
    return "[N/A]" if value is None else str(value)


def query_gpu(fields: list[str], state: dict) -> int:
    driver = state.get("driver") or DEFAULT_DRIVER
    for gpu in state.get("gpus") or []:
        print(", ".join(_field(gpu, f, driver) for f in fields))
    return 0


def query_apps(fields: list[str], state: dict) -> int:
    for app in state.get("apps") or []:
        row = {"pid": app.get("pid"), "used_memory": app.get("used", "[N/A]"), "gpu_uuid": app.get("uuid"),
               "process_name": app.get("name", "python")}
        print(", ".join(str(row.get(f, "[Not Supported]")) for f in fields))
    return 0


def main(argv: list[str]) -> int:
    state = load()
    if state.get("fail"):
        print(state["fail"], file=sys.stderr)
        return 9
    if not state.get("gpus") and not any(a.startswith("--query") for a in argv):
        print("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", file=sys.stderr)
        return 9
    fields: list[str] = []
    mode = None
    for arg in argv:
        if arg.startswith("--query-gpu="):
            mode, fields = "gpu", arg.split("=", 1)[1].split(",")
        elif arg.startswith("--query-compute-apps="):
            mode, fields = "apps", arg.split("=", 1)[1].split(",")
    if mode == "gpu":
        return query_gpu(fields, state)
    if mode == "apps":
        return query_apps(fields, state)
    print("fakehost nvidia-smi: only --query-gpu / --query-compute-apps are implemented", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
