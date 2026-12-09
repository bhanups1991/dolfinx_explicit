"""
Compare dolfinx_explicit vs. Abaqus/Explicit vs. Johnson & Holmquist (1988)
for the 3D Taylor Anvil benchmark (adiabatic C3D8 + BV).
All outputs saved under output/abaqus_comparisons/.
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
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
})


def load_csv(path: Path) -> dict[str, np.ndarray]:
    """Load time, axial length, and foot radius columns from a benchmark history CSV."""
    cols: dict[str, list[float]] = {"t_s": [], "L_m": [], "R_foot_m": []}
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def make_figure(
    repo_root: Path = _ROOT,
    dolfinx_csv: Path | None = None,
    abaqus_csv: Path | None = None,
) -> Path:
    """Generate axial shortening and radial mushrooming comparison figure."""
    out_dir = repo_root / "output/abaqus_comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)

    dx_default = out_dir / "dolfinx_taylor_coarse_c3d8_bv_history.csv"
    if not dx_default.exists():
        dx_default = out_dir / "dolfinx_taylor_adiab_c3d8_bv_history.csv"
    abq_default = out_dir / "abaqus_taylor_coarse_c3d8_bv_history.csv"
    if not abq_default.exists():
        abq_default = out_dir / "abaqus_taylor_adiab_c3d8_bv_history.csv"

    dx_path = dolfinx_csv if dolfinx_csv is not None else dx_default
    abq_path = abaqus_csv if abaqus_csv is not None else abq_default

    series = [
        (
            dx_path,
            "dolfinx_explicit (Hex8 + F-bar + BV)",
            "#0072B2",
            "-",
            2.0,
        ),
        (
            abq_path,
            "Abaqus/Explicit (C3D8 + BV)",
            "#D55E00",
            "--",
            2.0,
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), constrained_layout=True)

    plotted_any = False
    for path, label, color, ls, lw in series:
        if path.exists():
            d = load_csv(path)
            if d["t_s"].size > 0:
                t_us = d["t_s"] * 1e6
                ax1.plot(t_us, d["L_m"] * 1e3, label=label, color=color, ls=ls, lw=lw)
                ax2.plot(t_us, d["R_foot_m"] * 1e3, label=label, color=color, ls=ls, lw=lw)
                plotted_any = True

    if not plotted_any:
        print("Warning: no benchmark CSV series found; plotting experimental reference lines only.")

    ax1.axhline(16.20, color="black", ls=":", lw=1.6, label="Exp. (16.20 mm)")
    ax2.axhline(6.75, color="black", ls=":", lw=1.6, label="Exp. (6.75 mm)")

    ax1.set_xlabel(r"Time $t$ ($\mu$s)")
    ax1.set_ylabel(r"Cylinder length $L(t)$ (mm)")
    ax1.set_title(r"(a) Axial shortening")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="0.7")

    ax2.set_xlabel(r"Time $t$ ($\mu$s)")
    ax2.set_ylabel(r"Foot radius $R_f(t)$ (mm)")
    ax2.set_title(r"(b) Radial mushrooming")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="0.7")

    out_pdf = out_dir / "fig_taylor_adiab_c3d8_bv_comparison.pdf"
    out_png = out_dir / "fig_taylor_adiab_c3d8_bv_comparison.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Taylor Anvil (adiabatic C3D8 + BV) comparison.")
    parser.add_argument("--repo-root", type=Path, default=_ROOT)
    parser.add_argument("--dolfinx-csv", type=Path, default=None)
    parser.add_argument("--abaqus-csv", type=Path, default=None)
    args = parser.parse_args()
    make_figure(
        repo_root=args.repo_root,
        dolfinx_csv=args.dolfinx_csv,
        abaqus_csv=args.abaqus_csv,
    )


if __name__ == "__main__":
    main()
