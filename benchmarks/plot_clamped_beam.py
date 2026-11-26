"""
Generate Section 3.4 publication figure for the 3D Impulsively Loaded Clamped
Al 6061-T6 Beam benchmark (Menkes & Opat, 1973; Jones, 2012), styled to match
the Section 3.2 Taylor Anvil figures.
"""

from pathlib import Path
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Match fig_taylor_geometry.png: compact manuscript size, Computer Modern serif,
# inward ticks on all 4 sides, thicker spines, Okabe-Ito palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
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

try:
    import postprocessing.plot_style as _ps
    for _fn in ("apply_publication_style", "set_publication_style", "apply_style"):
        if hasattr(_ps, _fn):
            getattr(_ps, _fn)()
            break
except Exception:
    pass


def jones_wf_over_h(v0: float, L: float = 0.100, H: float = 0.00635, rho: float = 2700.0, sigma0: float = 324.0e6) -> float:
    lam = 4.0 * rho * (v0 ** 2) * (L ** 2) / (sigma0 * (H ** 2))
    return 0.5 * (np.sqrt(1.0 + 0.75 * lam) - 1.0)


def load_csv(path: Path):
    cols = {
        "t_s": [], "w_mid_m": [], "w_over_H": [],
        "KE_J": [], "IE_J": [], "PD_J": [], "energy_rel_err": [],
    }
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(row[k]))
    data = {k: np.array(v, dtype=np.float64) for k, v in cols.items()}
    data["t_ms"] = data["t_s"] * 1.0e3
    return data


def fmt_sci(val: float) -> str:
    exp = int(np.floor(np.log10(abs(val)))) if val != 0.0 else 0
    mant = val / (10.0 ** exp)
    return rf"{mant:.2f} \times 10^{{{exp}}}"


def make_figure(
    data_dir: Path = Path("output/clamped_beam"),
    out_dir: Path = Path("paper/figures/clamped_beam"),
):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Okabe-Ito colorblind-safe palette matching Taylor Anvil
    cases = [
        ("v40_fbar1",  40.0,  r"$v_0=40\ \mathrm{m/s}$ ($\bar{\mathbf{F}}$-Hex8)",  "#0072B2", "-"),
        ("v70_fbar0",  70.0,  r"$v_0=70\ \mathrm{m/s}$ (std. Hex8)",                "#D55E00", "--"),
        ("v70_fbar1",  70.0,  r"$v_0=70\ \mathrm{m/s}$ ($\bar{\mathbf{F}}$-Hex8)",  "#D55E00", "-"),
        ("v100_fbar1", 100.0, r"$v_0=100\ \mathrm{m/s}$ ($\bar{\mathbf{F}}$-Hex8)", "#009E73", "-"),
    ]

    loaded = {}
    for tag, _, _, _, _ in cases:
        p = data_dir / f"clamped_beam_{tag}.csv"
        if p.exists():
            loaded[tag] = load_csv(p)

    if not loaded:
        raise FileNotFoundError(f"No clamped_beam_*.csv files found in {data_dir}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), constrained_layout=True)

    # --- Panel (a): Normalized midpoint deflection w_mid(t) / H ---
    for tag, v0, label, color, ls in cases:
        if tag in loaded:
            d = loaded[tag]
            ax1.plot(d["t_ms"], d["w_over_H"], label=label, color=color, linestyle=ls, lw=2.0)
            if tag.endswith("fbar1"):
                ax1.axhline(jones_wf_over_h(v0), color=color, ls=":", lw=1.3, alpha=0.85)

    ax1.plot([], [], color="black", ls=":", lw=1.4, label=r"Jones (2012) $W_f/H$")
    ax1.set_ylim(0.0, 5.15)
    ax1.set_xlabel(r"Time $t$ (ms)")
    ax1.set_ylabel(r"Midpoint deflection $w_{\mathrm{mid}} / H$")
    ax1.set_title(r"(a) Midpoint deflection")
    ax1.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.95, edgecolor="0.7", fontsize=7.5)

    # --- Panel (b): Discrete energy balance (v0 = 70 m/s, F-bar) ---
    en_tag = "v70_fbar1" if "v70_fbar1" in loaded else next(iter(loaded))
    d_en = loaded[en_tag]
    max_err = float(np.max(d_en["energy_rel_err"]))

    ax2.plot(d_en["t_ms"], d_en["KE_J"], label=r"Kinetic ($KE$)", color="#0072B2", lw=2.0)
    ax2.plot(d_en["t_ms"], d_en["IE_J"], label=r"Internal ($IE$)", color="#D55E00", ls="--", lw=2.0)
    ax2.plot(d_en["t_ms"], d_en["PD_J"], label=r"Plastic ($PD$)", color="#009E73", ls="-.", lw=1.8)
    ax2.plot(d_en["t_ms"], d_en["KE_J"] + d_en["IE_J"], label=r"Total ($KE+IE$)", color="black", ls=":", lw=1.8)

    ax2.set_xlabel(r"Time $t$ (ms)")
    ax2.set_ylabel(r"Energy (J)")
    ax2.set_title(rf"(b) Energy balance ($\max\,\varepsilon_E = {fmt_sci(max_err)}$)")
    ax2.legend(loc="center right", frameon=True, framealpha=0.95, edgecolor="0.7", fontsize=8.0)

    out_pdf = out_dir / "fig_clamped_beam.pdf"
    out_png = out_dir / "fig_clamped_beam.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    make_figure()