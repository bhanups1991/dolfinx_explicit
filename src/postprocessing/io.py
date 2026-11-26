"""Minimal MPI-safe I/O utilities for history CSV and ParaView XDMF export."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from mpi4py import MPI
from dolfinx import fem, io, mesh


def save_history_csv(
    history: list[dict],
    path: str | Path,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """Write time-history diagnostics returned by ExplicitDynamicsSolver.run() to CSV on rank 0."""
    if comm.rank != 0 or not history:
        return

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def write_field_xdmf(
    domain: mesh.Mesh,
    fields: fem.Function | Iterable[fem.Function],
    path: str | Path,
    t: float = 0.0,
) -> None:
    """Export mesh and one or more DOLFINx Function fields to XDMF for ParaView."""
    out = Path(path)
    if domain.comm.rank == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
    domain.comm.barrier()

    funcs = [fields] if isinstance(fields, fem.Function) else list(fields)
    with io.XDMFFile(domain.comm, str(out), "w") as xdmf:
        xdmf.write_mesh(domain)
        for fn in funcs:
            xdmf.write_function(fn, t)