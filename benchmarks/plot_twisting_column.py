"""
Generate Section 3.3 publication figure for the 3D Neo-Hookean Twisting Column
benchmark (Lee, Gil, & Bonet, 2013; Haider et al., 2017), styled to match
fig_taylor_geometry.pdf and fig_taylor_energy.pdf.
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


def apply_taylor_style():
    """Match exact typography, ticks, spines, and grid of the Taylor Anvil figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.6,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "0.7",
    })


def load_csv(path: Path):
    cols = {
        "t_s": [], "theta_top_deg": [], "H_m": [],
        "KE_J": [], "IE_J": [], "energy_rel_err": [], "lambda_min": [],
    }
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(row[k]))
    data = {k: np.array(v, dtype=np.float64) for k, v in cols.items()}
    data["theta_unwrapped_deg"] = np.rad2deg(np.unwrap(np.deg2rad(data["theta_top_deg"])))
    data["t_ms"] = data["t_s"] * 1.0e3
    return data


def make_figure(
    data_dir: Path = Path("output/twisting_column"),
    out_dir: Path = Path("paper/figures/twisting_column"),
):
    apply_taylor_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Okabe-Ito palette matching Taylor Anvil figures
    cases = {
        "nu045_fbar0": (r"$\nu = 0.45$, $\mathrm{Hex8}$", "#0072B2", "--"),
        "nu045_fbar1": (r"$\nu = 0.45$, $\bar{\mathbf{F}}\text{-Hex8}$", "#009E73", ":"),
        "nu0495_fbar0": (r"$\nu = 0.495$, $\mathrm{Hex8}$", "#E69F00", "-."),
        "nu0495_fbar1": (r"$\nu = 0.495$, $\bar{\mathbf{F}}\text{-Hex8}$", "#D55E00", "-"),
    }

    loaded = {}
    for tag in cases:
        p = data_dir / f"twisting_column_{tag}.csv"
        if p.exists():
            loaded[tag] = load_csv(p)

    if not loaded:
        raise FileNotFoundError(f"No twisting_column_*.csv files found in {data_dir}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)

    # --- Panel (a): Top-face twist history ---
    for tag, (label, color, ls) in cases.items():
        if tag in loaded:
            d = loaded[tag]
            ax1.plot(d["t_ms"], d["theta_unwrapped_deg"], label=label, color=color, linestyle=ls, lw=2.0)

    ax1.set_xlabel(r"Time $t$ (ms)")
    ax1.set_ylabel(r"Twist angle $\theta_{\mathrm{top}}$ (deg)")
    ax1.set_title(r"(a) Top-face twist history")
    ax1.legend(loc="lower center", frameon=True)

    # --- Panel (b): Reversible elastic energy partition ---
    energy_tag = "nu0495_fbar1" if "nu0495_fbar1" in loaded else next(iter(loaded))
    d_en = loaded[energy_tag]
    ke_mj = d_en["KE_J"] * 1.0e-6
    ie_mj = d_en["IE_J"] * 1.0e-6
    tot_mj = ke_mj + ie_mj
    max_err = float(np.max(d_en["energy_rel_err"]))

    ax2.plot(d_en["t_ms"], ke_mj, label=r"Kinetic ($KE$)", color="#0072B2", lw=2.0)
    ax2.plot(d_en["t_ms"], ie_mj, label=r"Internal ($IE$)", color="#D55E00", ls="--", lw=2.0)
    ax2.plot(d_en["t_ms"], tot_mj, label=r"Total ($KE+IE$)", color="black", ls=":", lw=2.0)

    ax2.set_xlabel(r"Time $t$ (ms)")
    ax2.set_ylabel(r"Energy (MJ)")
    ax2.set_title(rf"(b) Energy balance ($\max\,\epsilon_E = {max_err:.2e}$)")
    ax2.legend(loc="center right", frameon=True)

    out_pdf = out_dir / "fig_twisting_column.pdf"
    out_png = out_dir / "fig_twisting_column.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    make_figure()