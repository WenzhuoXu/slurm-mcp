"""``slurm-mcp monitor status|takeover``: the human escape hatch out of a lease held by a process that is gone.

A lease held by a *live* holder is never taken automatically (design section 5.8), so the tools that refuse to
reconcile point the user here. These tests pin that the commands exist, report the holder, and refuse a live
holder unless ``--force``.
"""
from __future__ import annotations

import pytest

from slurm_mcp import cli, server
from slurm_mcp.store import Store


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    """Point the CLI at an isolated ledger."""
    path = tmp_path / "state.db"
    monkeypatch.setattr(server, "state_db_path", lambda: path)
    return path


def run(*argv: str) -> None:
    cli.main(list(argv))


def test_status_without_a_lease(ledger, capsys):
    run("monitor", "status")
    assert "no monitor lease" in capsys.readouterr().out


def test_status_names_the_holder_and_its_liveness(ledger, capsys):
    other = Store(ledger, pid=4242, host="otherbox")
    try:
        other.write_sync(lambda c: other.lease_acquire(c))
    finally:
        other.close()
    run("monitor", "status")
    out = capsys.readouterr().out
    assert "pid 4242" in out and "otherbox" in out and "cannot be checked" in out


def test_takeover_refuses_a_holder_it_cannot_prove_is_gone(ledger, capsys):
    other = Store(ledger, pid=4242, host="otherbox")
    try:
        other.write_sync(lambda c: other.lease_acquire(c))
    finally:
        other.close()
    with pytest.raises(SystemExit) as ei:
        run("monitor", "takeover")
    assert "still held by pid 4242" in str(ei.value) and "--force" in str(ei.value)

    run("monitor", "takeover", "--force")
    assert "lease taken" in capsys.readouterr().out
    # the old holder's fenced writes now fail, which is what stops a second Monitor writing job states
    stale = Store(ledger, pid=4242, host="otherbox")
    try:
        assert stale.write_sync(lambda c: stale.lease_renew(c, 1)) is False
    finally:
        stale.close()


def test_takeover_of_a_free_lease_just_takes_it(ledger, capsys):
    run("monitor", "takeover")
    assert "lease taken" in capsys.readouterr().out
