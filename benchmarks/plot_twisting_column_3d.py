"""
Render a 4-panel 3D comparison of deformed twisting columns at peak twist (t = 90 ms),
colored by cell hydrostatic pressure p = -tr(sigma)/3 (MPa), matched to the 7.2 in
serif publication style of the Taylor Anvil figures.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def apply_taylor_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.titlesize": 9.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
    })


def make_3d_figure(
    data_dir: Path = Path("output/twisting_column"),
    out_dir: Path = Path("paper/figures/twisting_column"),
):
    apply_taylor_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("nu045_fbar0", r"(a) $\nu=0.45$, $\mathrm{Hex8}$"),
        ("nu045_fbar1", r"(b) $\nu=0.45$, $\bar{\mathbf{F}}\text{-Hex8}$"),
        ("nu0495_fbar0", r"(c) $\nu=0.495$, $\mathrm{Hex8}$"),
        ("nu0495_fbar1", r"(d) $\nu=0.495$, $\bar{\mathbf{F}}\text{-Hex8}$"),
    ]

    snaps = {}
    all_p = []
    for tag, _ in panels:
        p = data_dir / f"snapshot_{tag}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Re-run twisting_column_3d.py first.")
        d = np.load(p)
        snaps[tag] = (d["quads"], d["pressure_mpa"])
        all_p.append(np.abs(d["pressure_mpa"]))

    p_lim = float(np.percentile(np.concatenate(all_p), 98))
    norm = colors.Normalize(vmin=-p_lim, vmax=p_lim)
    cmap = cm.coolwarm

    # Same 7.2 in width as 2D figures so fonts match 1-to-1 in the PDF
    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(
        1, 5,
        width_ratios=[1, 1, 1, 1, 0.07],
        wspace=-0.18,
        left=-0.04, right=0.89, top=0.98, bottom=0.08,
    )

    for idx, (tag, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx], projection="3d")
        quads, p_mpa = snaps[tag]

        poly = Poly3DCollection(
            quads,
            facecolors=cmap(norm(p_mpa)),
            edgecolors=(0.15, 0.15, 0.15, 0.25),
            linewidths=0.22,
        )
        ax.add_collection3d(poly)

        ax.set_xlim(-0.80, 0.80)
        ax.set_ylim(-0.80, 0.80)
        ax.set_zlim(-0.10, 6.20)
        ax.set_box_aspect((1.60, 1.60, 6.30))
        ax.view_init(elev=18, azim=35)
        ax.set_axis_off()
        ax.set_title(title, y=-0.1, pad=0)

    cax = fig.add_subplot(gs[0, 4])
    pos = cax.get_position()
    scale = 0.65  # 65% of current height; adjust as needed
    cax.set_position([pos.x0, pos.y0 + 0.5 * (1.0 - scale) * pos.height, pos.width, scale * pos.height])
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Hydrostatic pressure $p$ (MPa)")
    cbar.ax.tick_params(direction="in")

    out_pdf = out_dir / "fig_twisting_column_3d.pdf"
    out_png = out_dir / "fig_twisting_column_3d.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    print(f"Saved {out_pdf} and {out_png} (shared scale +/-{p_lim:.2f} MPa)")


if __name__ == "__main__":
    make_3d_figure()