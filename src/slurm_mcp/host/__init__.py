"""The scheduler layer for machines that have no scheduler (design section 14).

A profile with ``scheduler="none"`` is a plain SSH machine: a lab GPU box, a workstation, a cloud VM. Nothing
queues work there, so this package provides what SLURM provides on a cluster -- capability discovery
(:mod:`~slurm_mcp.host.commands`, :mod:`~slurm_mcp.host.parse`), a client over the same transport
(:mod:`~slurm_mcp.host.client`), device arbitration (:mod:`~slurm_mcp.host.gpus`) and the launch/reconcile path
(:mod:`~slurm_mcp.host.runner`). Everything else -- the ledger, events, notifications, transfers and the file
tools -- is shared with the SLURM path unchanged.

Mirrors ``slurm/``: ``commands`` and ``parse`` are pure, ``client`` does the I/O.
"""
from __future__ import annotations

HOST_PARTITION = "local"          # the single pseudo-partition of a machine, so target keys read "drc:local"

__all__ = ["HOST_PARTITION"]
