"""
Compare dolfinx_explicit vs. Abaqus/Explicit vs. Johnson & Holmquist (1988)
for the 3D Taylor Anvil benchmark, styled to match fig_taylor_geometry.png.
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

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


def load_csv(path: Path):
    cols = {"t_s": [], "L_m": [], "R_foot_m": []}
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.array(v) for k, v in cols.items()}


def make_figure():
    out_dir = Path("paper/figures/taylor_anvil")
    out_dir.mkdir(parents=True, exist_ok=True)

    series = [
        (Path("output/taylor_anvil/taylor_anvil_history.csv"),
         r"\texttt{dolfinx\_explicit} ($\bar{\mathbf{F}}$-Hex8 + BV)", "#D55E00", "-", 2.0),
        (Path("abaqus/taylor_anvil/inps/taylor_adiab_c3d8_bv.csv"),
         r"Abaqus/Explicit (\texttt{C3D8} + BV)", "#0072B2", "--", 2.0),
        (Path("abaqus/taylor_anvil/inps/taylor_adiab_c3d8r_bv.csv"),
         r"Abaqus/Explicit (\texttt{C3D8R} + BV)", "#009E73", "-.", 1.9),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), constrained_layout=True)

    for path, label, color, ls, lw in series:
        if path.exists():
            d = load_csv(path)
            t_us = d["t_s"] * 1e6
            ax1.plot(t_us, d["L_m"] * 1e3, label=label, color=color, ls=ls, lw=lw)
            ax2.plot(t_us, d["R_foot_m"] * 1e3, label=label, color=color, ls=ls, lw=lw)

    ax1.axhline(16.20, color="black", ls=":", lw=1.6, label=r"Exp. (16.20 mm)")
    ax2.axhline(6.75, color="black", ls=":", lw=1.6, label=r"Exp. (6.75 mm)")

    ax1.set_xlabel(r"Time $t$ ($\mu$s)")
    ax1.set_ylabel(r"Cylinder length $L(t)$ (mm)")
    ax1.set_title(r"(a) Axial shortening")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="0.7")

    ax2.set_xlabel(r"Time $t$ ($\mu$s)")
    ax2.set_ylabel(r"Foot radius $R_f(t)$ (mm)")
    ax2.set_title(r"(b) Radial mushrooming")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="0.7")

    fig.savefig(out_dir / "fig_taylor_abaqus_comparison.pdf", dpi=300)
    fig.savefig(out_dir / "fig_taylor_abaqus_comparison.png", dpi=300)
    print(f"Saved {out_dir / 'fig_taylor_abaqus_comparison.pdf'}")


if __name__ == "__main__":
    make_figure()