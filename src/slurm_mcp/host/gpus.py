"""Device arbitration on a machine with no scheduler (design section 14.7).

Nothing on a plain machine enforces who may use which GPU, so slurm-mcp arbitrates by etiquette: it reads what
the devices are actually doing, avoids anything already in use, records what it handed out in the ledger, and
pins the payload with ``CUDA_VISIBLE_DEVICES``. That is weaker than a scheduler -- another user can still start
a job on "our" device, and will -- so every decision carries the reason it was made, and a refusal names who
holds what.

Pure functions over the ``gpus`` list of :func:`slurm_mcp.host.parse.parse_gpus` plus the holdings the ledger
knows about. No I/O.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# An idle device is rarely at exactly zero: a display server, the persistence daemon or ECC scrubbing holds a
# few hundred MiB, and drc's device 3 drives a console. Judge occupancy with a threshold, not equality.
FREE_MEM_MB = 512.0
FREE_UTIL_PCT = 15.0


@dataclass
class Selection:
    """The outcome of one placement decision on a machine."""

    devices: list[int] = field(default_factory=list)        # chosen device indices, lowest first
    why_not: dict[int, str] = field(default_factory=dict)   # index -> why it was not available
    cap_note: str | None = None                             # why the etiquette cap allowed fewer than asked
    wanted: int = 0
    total: int = 0

    @property
    def enough(self) -> bool:
        return len(self.devices) >= self.wanted

    @property
    def visible_devices(self) -> str:
        """The ``CUDA_VISIBLE_DEVICES`` value for the chosen devices."""
        return ",".join(str(i) for i in self.devices)

    def summary(self) -> str:
        """One line for a tool result: what was taken, or what stands in the way."""
        if self.enough:
            if not self.devices:
                return "no GPU requested"
            return f"GPU {self.visible_devices} of {self.total}"
        got = (f"only {len(self.devices)} of the {self.wanted} GPUs asked for are free"
               if self.devices else f"none of the {self.wanted} GPUs asked for are free")
        return f"{got} ({self.total} on the machine; {self.blockers()})"

    def blockers(self) -> str:
        """Why each device is unavailable, for an error message or a queued job's reason."""
        parts = [f"GPU {i} {why}" for i, why in sorted(self.why_not.items())]
        if self.cap_note:
            parts.append(self.cap_note)
        return "; ".join(parts) or "the machine reports no devices at all"


def _proc_label(proc: Mapping[str, Any]) -> str:
    who = proc.get("user") or "someone"
    mem = proc.get("used_mb")
    command = (proc.get("command") or "").split()
    name = command[0].rsplit("/", 1)[-1] if command else "a process"
    tail = f", {float(mem) / 1024:.1f} GB" if isinstance(mem, (int, float)) else ""
    return f"{who}'s {name} (pid {proc.get('pid')}{tail})"


def occupancy(gpu: Mapping[str, Any], *, mine: Iterable[int] = (), min_free_mb: float | None = None,
              free_mem_mb: float = FREE_MEM_MB, free_util_pct: float = FREE_UTIL_PCT) -> str | None:
    """Why this device is not available, or None when it is.

    ``mine`` are pids this server started: a device busy only with our own processes is reported as such by the
    caller (through ``held``), not here, so a stale ledger entry can never hide a real occupant.
    """
    mine = {int(p) for p in mine}
    others = [p for p in (gpu.get("processes") or []) if int(p.get("pid") or -1) not in mine]
    if others:
        return "in use by " + ", ".join(_proc_label(p) for p in others[:2]) + (
            f" and {len(others) - 2} more" if len(others) > 2 else "")
    used = gpu.get("mem_used_mb")
    if isinstance(used, (int, float)) and used > free_mem_mb:
        return f"has {float(used) / 1024:.1f} GB of memory in use by a process we cannot see"
    util = gpu.get("util_pct")
    if isinstance(util, (int, float)) and util > free_util_pct:
        return f"is {float(util):.0f}% utilised by a process we cannot see"
    free = gpu.get("mem_free_mb")
    if min_free_mb is not None and isinstance(free, (int, float)) and free < min_free_mb:
        return f"has only {float(free) / 1024:.1f} GB free, less than the {min_free_mb / 1024:.1f} GB asked for"
    mode = (gpu.get("compute_mode") or "").lower()
    if mode.startswith("prohibited"):
        return "has compute mode Prohibited (the owner disabled compute on it)"
    return None


def matches_type(gpu: Mapping[str, Any], wanted: Sequence[str] | None) -> bool:
    """``gpu_types`` match: a case-insensitive substring of the device name (``"rtx 4000"``, ``"a100"``)."""
    if not wanted:
        return True
    name = (gpu.get("name") or "").lower()
    return any(str(w).strip().lower() in name for w in wanted if str(w).strip())


def select(gpus: Sequence[Mapping[str, Any]], want: int, *, exclude: Sequence[int] = (),
           max_gpus: int | None = None, held: Mapping[int, str] | None = None,
           gpu_types: Sequence[str] | None = None, min_free_mb: float | None = None,
           mine: Iterable[int] = ()) -> Selection:
    """Choose ``want`` devices, preferring the emptiest and lowest-numbered (design section 14.7).

    ``exclude`` is the profile's ``gpus_exclude``; ``held`` maps device index -> the handle that already holds
    it in this ledger; ``max_gpus`` is the profile's etiquette cap on how many of the machine's devices this
    server may hold at once (counting ``held``). Never raises: an impossible request comes back with
    ``enough=False`` and a reason per device, which is what the caller turns into an error or a QUEUED hold.
    """
    held = {int(k): v for k, v in (held or {}).items()}
    excluded = {int(i) for i in exclude}
    sel = Selection(wanted=max(0, int(want)), total=len(gpus))
    if sel.wanted == 0:
        return sel
    room = sel.wanted
    if max_gpus is not None:
        room = min(room, max(0, int(max_gpus) - len(held)))
        if room < sel.wanted:
            holders = ", ".join(sorted(set(held.values())))
            sel.cap_note = (f"the profile's max_gpus={max_gpus} leaves room for {room} more "
                            f"({len(held)} already held" + (f" by {holders}" if holders else "") + ")")
    free: list[tuple[float, float, int]] = []
    for gpu in gpus:
        index = int(gpu.get("index"))
        if index in excluded:
            sel.why_not[index] = "is excluded by the profile's gpus_exclude"
            continue
        if index in held:
            sel.why_not[index] = f"is held by {held[index]}"
            continue
        if not matches_type(gpu, gpu_types):
            sel.why_not[index] = f"is a {gpu.get('name') or 'different device'}, not {'/'.join(gpu_types or [])}"
            continue
        why = occupancy(gpu, mine=mine, min_free_mb=min_free_mb)
        if why:
            sel.why_not[index] = why
            continue
        used = gpu.get("mem_used_mb")
        util = gpu.get("util_pct")
        free.append((float(used if isinstance(used, (int, float)) else 0.0),
                     float(util if isinstance(util, (int, float)) else 0.0), index))
    free.sort()
    sel.devices = sorted(index for _, _, index in free[:room])
    return sel


def held_devices(rows: Iterable[Mapping[str, Any]]) -> dict[int, str]:
    """``{device index: handle}`` from live ledger rows carrying a ``gpu_devices`` list in their target.

    Rows are the live jobs and allocations of one machine; a row without devices simply holds none.
    """
    out: dict[int, str] = {}
    for row in rows:
        handle = str(row.get("handle") or "?")
        for index in row.get("gpu_devices") or []:
            try:
                out.setdefault(int(index), handle)
            except (TypeError, ValueError):
                continue
    return out


# --- the claim ledger -----------------------------------------------------------------------------
#
# Which handle holds which device lives in one `kv` row per machine, `host_devices.<cluster>` =
# {handle: [index, ...]}. It is a claim, not a lock: nothing on the machine enforces it, so the tick
# prunes handles that are no longer live (`live_only`) and occupancy is always judged from what the
# devices actually report as well. Pure functions here; the store I/O belongs to the caller.

DEVICES_KEY_PREFIX = "host_devices."


def devices_key(cluster: str) -> str:
    return f"{DEVICES_KEY_PREFIX}{cluster}"


def claims_to_held(claims: Mapping[str, Any] | None) -> dict[int, str]:
    """``{handle: [indices]}`` -> ``{index: handle}`` (the first claimant of a device wins)."""
    out: dict[int, str] = {}
    for handle, indices in (claims or {}).items():
        for index in indices or []:
            try:
                out.setdefault(int(index), str(handle))
            except (TypeError, ValueError):
                continue
    return out


def with_claim(claims: Mapping[str, Any] | None, handle: str, devices: Sequence[int]) -> dict[str, list[int]]:
    """``claims`` plus ``handle`` holding ``devices`` (an empty list is recorded, so "holds nothing" is a fact)."""
    out = {str(k): [int(i) for i in (v or [])] for k, v in (claims or {}).items()}
    out[str(handle)] = sorted({int(i) for i in devices})
    return out


def without_claim(claims: Mapping[str, Any] | None, handle: str) -> dict[str, list[int]]:
    """``claims`` with ``handle`` removed (called when a job reaches a terminal state)."""
    return {str(k): [int(i) for i in (v or [])] for k, v in (claims or {}).items() if str(k) != str(handle)}


def live_only(claims: Mapping[str, Any] | None, live_handles: Iterable[str]) -> dict[str, list[int]]:
    """Drop claims whose handle is no longer live, so a crashed job cannot hold a device for ever."""
    live = {str(h) for h in live_handles}
    return {str(k): [int(i) for i in (v or [])] for k, v in (claims or {}).items() if str(k) in live}


def describe(gpus: Sequence[Mapping[str, Any]], held: Mapping[int, str] | None = None) -> str:
    """``"2/4 GPUs free (1,2 busy)"`` for a one-line cluster summary."""
    if not gpus:
        return "no GPUs"
    held = held or {}
    busy = [int(g["index"]) for g in gpus
            if int(g["index"]) in held or occupancy(g) is not None]
    n = len(gpus) - len(busy)
    out = f"{n}/{len(gpus)} GPU{'s' if len(gpus) != 1 else ''} free"
    if busy:
        out += f" ({','.join(str(i) for i in sorted(busy))} busy)"
    return out


__all__ = ["FREE_MEM_MB", "FREE_UTIL_PCT", "DEVICES_KEY_PREFIX", "Selection", "occupancy", "matches_type",
           "select", "held_devices", "describe", "devices_key", "claims_to_held", "with_claim", "without_claim",
           "live_only"]
