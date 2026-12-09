"""
Plot end-to-end MPI strong-scaling wall time, speedup S(P) against linear
reference, and parallel efficiency E(P) from e2e_unified.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    
    # "font.size": 10,
    # "axes.titlesize": 10.5,
    # "axes.labelsize": 10,
    # "xtick.labelsize": 9,
    # "ytick.labelsize": 9,
    # "legend.fontsize": 8.0,
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
})


def load_e2e_rows(csv_path: Path) -> list[dict[str, float | int | str]]:
    """Load end-to-end timing rows from e2e_unified.csv."""
    rows: list[dict[str, float | int | str]] = []
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "mesh_tier": r["mesh_tier"].strip(),
                "t_end_s": float(r["t_end_s"]),
                "cells": int(r["cells"]),
                "qps": int(r["qps"]),
                "solver": r["solver"].strip(),
                "mpi_ranks": int(r["mpi_ranks"]),
                "omp_threads": int(r["omp_threads"]),
                "rep": int(r["rep"]),
                "wall_s": float(r["wall_s"]),
            })
    return rows


def summarize_series(rows: list[dict[str, float | int | str]]):
    """Compute mean, std, relative speedup, and parallel efficiency."""
    p_vals = sorted({int(r["mpi_ranks"]) for r in rows})
    means, stds = [], []
    for p in p_vals:
        vals = np.asarray(
            [float(r["wall_s"]) for r in rows if int(r["mpi_ranks"]) == p],
            dtype=np.float64,
        )
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0)

    P = np.asarray(p_vals, dtype=np.float64)
    T = np.asarray(means, dtype=np.float64)
    T_std = np.asarray(stds, dtype=np.float64)

    P_ref = P[0]
    T_ref = T[0]
    p_rel = P / P_ref
    S = T_ref / T
    S_std = S * np.sqrt((T_std[0] / T_ref) ** 2 + (T_std / T) ** 2)
    E = 100.0 * S / p_rel

    return P, P_ref, T, T_std, S, S_std, E


def plot_e2e_scaling(csv_path: Path, out_dir: Path, tier: str = "coarse") -> Path:
    """Plot 3-panel end-to-end runtime, speedup, and efficiency."""
    all_rows = [r for r in load_e2e_rows(csv_path) if r["mesh_tier"] == tier]
    solvers = [s for s in ("dolfinx_explicit", "abaqus_explicit") if any(r["solver"] == s for r in all_rows)]
    if not solvers:
        solvers = sorted({str(r["solver"]) for r in all_rows})

    # fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), constrained_layout=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    ax_t, ax_s, ax_e = axes

    styles = {
        "dolfinx_explicit": ("o-", "#0072B2", r"$\mathrm{dolfinx\_explicit}$"),
        "abaqus_explicit": ("s--", "#D55E00", "Abaqus/Explicit"),
    }

    p_max_all = 1.0
    p_ref_global = 1.0

    for solver in solvers:
        sub = [r for r in all_rows if r["solver"] == solver]
        P, P_ref, T, T_std, S, S_std, E = summarize_series(sub)
        p_max_all = max(p_max_all, float(np.max(P)))
        p_ref_global = P_ref
        fmt, color, label = styles.get(solver, ("^-", "#009E73", solver))

        # ax_t.errorbar(P, T, yerr=T_std, fmt=fmt, color=color, lw=1.6, capsize=3, label=label)
        # ax_s.errorbar(P, S, yerr=S_std, fmt=fmt, color=color, lw=1.6, capsize=3, label=label)
        # ax_e.plot(P, E, fmt, color=color, lw=1.6, label=label)
        ax_t.errorbar(P, T, yerr=T_std, fmt=fmt, color=color, lw=1.3, ms=4.0, capsize=2.2, label=label)
        ax_s.errorbar(P, S, yerr=S_std, fmt=fmt, color=color, lw=1.3, ms=4.0, capsize=2.2, label=label)
        ax_e.plot(P, E, fmt, color=color, lw=1.3, ms=4.0, label=label)

    p_grid = np.linspace(p_ref_global, p_max_all, 200)
    ax_s.plot(p_grid, p_grid / p_ref_global, "k--", lw=1.1, alpha=0.75, label="Ideal linear")
    ax_e.axhline(100.0, color="k", linestyle="--", lw=1.1, alpha=0.75, label="Ideal (100%)")

    xticks = [int(p) for p in sorted({int(r["mpi_ranks"]) for r in all_rows})] or [1, 2, 4, 8, 16, 32]
    yticks = [int(p / p_ref_global) for p in xticks] or [1, 2, 4, 8, 16, 32]

    ax_t.set_xscale("log", base=2)
    ax_t.set_yscale("log")
    ax_t.set_xticks(xticks)
    ax_t.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    
    # ax_t.set_xlabel(r"MPI ranks $P$ ($\log_2$ scale)")
    # ax_t.set_ylabel("Wall-clock time [s] ($\log_{10}$ scale)")
    ax_t.set_xlabel(r"MPI ranks $P$")
    ax_t.set_ylabel("Wall time [s]")
    
    ax_t.set_title(r"(a) Wall-clock runtime")
    ax_t.legend(frameon=True, edgecolor="0.7")

    base_tag = rf"S_{{{int(p_ref_global)}}}(P)" if p_ref_global > 1 else "S(P)"
    
    ax_s.set_xscale("log", base=2)
    ax_s.set_yscale("log", base=2)
    ax_s.set_xticks(xticks)
    ax_s.set_yticks(yticks)
    ax_s.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax_s.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    
    # ax_s.set_xlabel(r"MPI ranks $P$ ($\log_2$ scale)")
    # ax_s.set_ylabel(rf"Speedup ${base_tag}$ ($\log_2$ scale)")
    ax_s.set_xlabel(r"MPI ranks $P$")
    ax_s.set_ylabel(rf"Speedup ${base_tag}$")
    
    # ax_s.set_title(r"(b) Speedup vs. Amdahl's law")       # not showing this. not required. comparison with linear is enough. 
                                                            # moreover, the efficiency drop is not substantial, so no need to quantify
                                                            # the percentage of serial portion of the code. will add if reviewer asks.
    ax_s.set_title(r"(b) Strong-scaling speedup")
    ax_s.legend(frameon=True, edgecolor="0.7")


    eff_tag = rf"E_{{{int(p_ref_global)}}}(P)" if p_ref_global > 1 else "E(P)"
    ax_e.set_xscale("log", base=2)
    ax_e.set_xticks(xticks)
    ax_e.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax_e.set_ylim(0, 112)
    
    # ax_e.set_xlabel(r"MPI ranks $P$ ($\log_2$ scale)")
    # ax_e.set_ylabel(rf"Parallel efficiency ${eff_tag}$ [%]")
    ax_e.set_xlabel(r"MPI ranks $P$")
    ax_e.set_ylabel(rf"Efficiency ${eff_tag}$ [%]")
    
    ax_e.set_title(r"(c) Parallel efficiency")
    ax_e.legend(frameon=True, edgecolor="0.7")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"fig_e2e_scaling_{tier}.pdf"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_dir / f"fig_e2e_scaling_{tier}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot end-to-end MPI scaling.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons/e2e_unified.csv",
        help="Input CSV with end-to-end timing rows",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons",
        help="Output directory for generated scaling figures",
    )
    parser.add_argument(
        "--tier",
        type=str,
        default="coarse",
        choices=("coarse", "fine"),
        help="Mesh tier to plot",
    )
    args = parser.parse_args()
    if not args.csv.exists():
        print(f"E2E CSV not found: {args.csv}")
        return
    plot_e2e_scaling(args.csv, args.outdir, tier=args.tier)


if __name__ == "__main__":
    main()

