"""The Monitor's failure backoff must never stop the event loop.

A cluster that stays unreachable fails every tick, so ``failures[cluster]`` grows without bound. After 1,025
failures in a row (about six days at the 300 s cap) ``BACKOFF_MIN_S * 2 ** (n - 1)`` raised OverflowError
inside ``_loop``; the handler counted one more failure and went round again without awaiting anything, so the
server's event loop spun at 100 % CPU and no tool call was answered (seen 2026-12-18 with bridges2 offline).
"""
from __future__ import annotations

import asyncio

import pytest

from slurm_mcp import monitor as monitor_mod
from slurm_mcp.monitor import BACKOFF_MAX_S, BACKOFF_MIN_S, Monitor


def _bare_monitor() -> Monitor:
    m = Monitor.__new__(Monitor)
    m.failures = {}
    m.due = {}
    m.running = True
    m._kicks = {}
    m._locks = {}
    return m


@pytest.mark.parametrize("n", [1, 2, 5, 17, 1024, 1025, 5000, 10**6])
def test_backoff_is_bounded_for_any_failure_count(n: int) -> None:
    m = _bare_monitor()
    m.failures["gone"] = n
    secs = m.interval_for("gone")
    assert BACKOFF_MIN_S <= secs <= BACKOFF_MAX_S


def test_backoff_doubles_until_the_cap() -> None:
    m = _bare_monitor()
    got = []
    for n in range(1, 7):
        m.failures["gone"] = n
        got.append(m.interval_for("gone"))
    assert got == [30.0, 60.0, 120.0, 240.0, 300.0, 300.0]


async def test_loop_yields_after_an_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    m = _bare_monitor()
    slept: list[float] = []

    def boom(cluster: str) -> float:
        raise OverflowError("int too large to convert to float")

    async def fake_sleep(secs: float) -> None:
        slept.append(secs)
        if len(slept) >= 3:
            m.running = False

    m.interval_for = boom  # type: ignore[method-assign]

    async def run_tick(cluster: str) -> None:   # the first pass skips the wait and ticks once
        return None

    m.run_tick = run_tick  # type: ignore[method-assign]
    monkeypatch.setattr(monitor_mod.asyncio, "sleep", fake_sleep)
    await asyncio.wait_for(m._loop("gone"), timeout=5)
    assert slept == [BACKOFF_MIN_S] * 3
    assert m.failures["gone"] == 3
