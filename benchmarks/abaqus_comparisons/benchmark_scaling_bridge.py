"""
Benchmark VUMAT bridge marshalling overhead (`prep` vs `fortran`) and MPI /
OpenMP / hybrid scaling across cluster configurations, writing structured CSV
rows ready for Section 3.5 tables and scaling figures.

Usage:
    # Bridge overhead check across compiled VUMAT libraries
    mpirun -np 1 python benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
        --mode bridge --n-qp 4096 --n-steps 100

    # MPI / OpenMP / hybrid scaling run logged to CSV
    OMP_NUM_THREADS=1 mpirun -np 4 python benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
        --mode scaling --n-qp-per-rank 4096 --n-steps 100 \
        --out-csv output/abaqus_comparisons/scaling_results.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time
import numpy as np
from mpi4py import MPI

# Resolve repository root so src/ imports and default paths work from any directory
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

# Import VUMAT bridge timing controls and single-block evaluation function
from materials.vumat_wrapper import (
    get_vumat_timing,
    reset_vumat_timing,
    vumat_update_block,
)


def _make_model_inputs(model_name: str, nblock: int, lib_override: Path | None):
    """Build initial arrays and props vector for 'jc' (vumat_jc.f) or 'nh' (vumat_nh.f)."""
    # Select Johnson-Cook copper or Neo-Hookean rubber inputs
    if model_name == "jc":
        # 12-term adiabatic OFHC copper PROPS matching vumat_jc.f (nstatev = 3)
        rho = 8960.0
        cp = 383.0
        props = np.array(
            [124.0e9, 0.34, 90.0e6, 292.0e6, 0.31, 0.025, 1.0, 1.09, 293.0, 1356.0, rho * cp, 0.9],
            dtype=np.float64,
        )
        nstatev = 3
        cmname = "JC_COPPER"
        lib_path = lib_override or (_ROOT / "src/materials/libvumat_jc.so")
    elif model_name == "nh":
        # 2-term Neo-Hookean PROPS matching vumat_nh.f (nstatev = 1)
        rho = 1100.0
        props = np.array([17.0e6, 0.45], dtype=np.float64)
        nstatev = 1
        cmname = "NEO_HOOKEAN"
        lib_path = lib_override or (_ROOT / "src/materials/libvumat_nh.so")
    else:
        raise ValueError(f"Unsupported model '{model_name}'; choose 'jc' or 'nh'.")

    # Allocate contiguous float64 block arrays for strain increment, stress, statev, and energies
    straininc = np.zeros((nblock, 6), dtype=np.float64)
    straininc[:, 0] = -2.0e-4
    stressold = np.zeros((nblock, 6), dtype=np.float64)
    stateold = np.zeros((nblock, nstatev), dtype=np.float64)
    if model_name == "jc" and nstatev >= 3:
        # Initialize reference temperature T_ref = 293 K in STATEV(:, 3)
        stateold[:, 2] = 293.0
    enerinternold = np.zeros(nblock, dtype=np.float64)
    enerinelasold = np.zeros(nblock, dtype=np.float64)
    density = np.full(nblock, rho, dtype=np.float64)

    # Return tuple of initial inputs and compiled shared library path
    return (
        props,
        straininc,
        stressold,
        stateold,
        enerinternold,
        enerinelasold,
        density,
        cmname,
        str(lib_path),
    )


def run_bridge_timing(
    comm: MPI.Comm,
    model_name: str,
    nblock: int,
    n_steps: int,
    dt: float = 1.0e-8,
    lib_override: Path | None = None,
) -> dict[str, float | int | str]:
    """Measure Python buffer prep time vs. compiled Fortran time over n_steps."""
    # Build block arrays and reset bridge timing accumulators before measurement
    props, straininc, stressold, stateold, eint, einel, rho, cmname, lib_path = _make_model_inputs(
        model_name, nblock, lib_override
    )
    reset_vumat_timing()

    # Step through constitutive evaluations and copy views before buffer reuse
    t0 = time.perf_counter()
    for step in range(n_steps):
        s_new, sd_new, ei_new, ep_new = vumat_update_block(
            props=props,
            straininc=straininc,
            stressold=stressold,
            stateold=stateold,
            enerinternold=eint,
            enerinelasold=einel,
            density=rho,
            dt=dt,
            steptime=step * dt,
            totaltime=step * dt,
            cmname=cmname,
            lib_path=lib_path,
        )
        stressold = s_new.copy()
        stateold = sd_new.copy()
        eint = ei_new.copy()
        einel = ep_new.copy()
    elapsed_local = time.perf_counter() - t0

    # Read local wrapper timing counters and reduce max/sum across MPI ranks
    t_dict = get_vumat_timing()
    prep_max = comm.allreduce(float(t_dict.get("prep", 0.0)), op=MPI.MAX)
    fortran_max = comm.allreduce(float(t_dict.get("fortran", 0.0)), op=MPI.MAX)
    calls_total = comm.allreduce(int(t_dict.get("calls", 0)), op=MPI.SUM)
    wall_max = comm.allreduce(float(elapsed_local), op=MPI.MAX)

    # Compute bridge preparation percentage of combined prep + Fortran time
    denom = max(prep_max + fortran_max, 1.0e-30)
    bridge_pct = 100.0 * prep_max / denom

    # Return summary dictionary for printing and CSV logging
    return {
        "mode": "bridge",
        "model": model_name,
        "mpi_ranks": comm.size,
        "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
        "nblock_local": nblock,
        "n_steps": n_steps,
        "calls_total": calls_total,
        "prep_s": prep_max,
        "fortran_s": fortran_max,
        "wall_s": wall_max,
        "bridge_share_pct": bridge_pct,
    }


def _append_csv_row(csv_path: Path, row: dict) -> None:
    """Append a result dictionary to a CSV file, creating header if new."""
    # Ensure parent folder exists and write header only on first creation
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    """Parse CLI arguments, run bridge or scaling benchmark, and report results."""
    # Configure CLI flags for bridge timing vs. MPI/OpenMP scaling runs
    parser = argparse.ArgumentParser(description="Benchmark VUMAT bridge and scaling.")
    parser.add_argument("--mode", choices=("bridge", "scaling"), default="bridge")
    parser.add_argument("--model", choices=("jc", "nh"), default="jc")
    parser.add_argument("--n-qp", type=int, default=4096, help="Total QP count in bridge mode")
    parser.add_argument(
        "--n-qp-per-rank",
        type=int,
        default=4096,
        help="Quadrature points per MPI rank in scaling mode",
    )
    parser.add_argument("--n-steps", type=int, default=100, help="Number of explicit steps")
    parser.add_argument("--lib-path", type=Path, default=None, help="Optional explicit .so path")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional output CSV path")
    args = parser.parse_args()

    # Initialize MPI communicator and divide work across ranks in bridge mode
    comm = MPI.COMM_WORLD
    if args.mode == "bridge":
        nblock_local = max(1, args.n_qp // max(comm.size, 1))
    else:
        nblock_local = max(1, args.n_qp_per_rank)

    # Execute benchmark step loop and synchronize timing metrics
    summary = run_bridge_timing(
        comm=comm,
        model_name=args.model,
        nblock=nblock_local,
        n_steps=args.n_steps,
        lib_override=args.lib_path,
    )

    # Rank 0 prints formatted summary and optionally appends to CSV
    if comm.rank == 0:
        print(
            f"[{summary['mode']}] model={summary['model']} | P={summary['mpi_ranks']} | "
            f"T={summary['omp_threads']} | nblock_local={summary['nblock_local']} | "
            f"steps={summary['n_steps']} | prep={summary['prep_s']:.6f} s | "
            f"fortran={summary['fortran_s']:.6f} s | bridge={summary['bridge_share_pct']:.2f}% | "
            f"wall={summary['wall_s']:.6f} s"
        )
        if args.out_csv is not None:
            _append_csv_row(args.out_csv, summary)


if __name__ == "__main__":
    main()