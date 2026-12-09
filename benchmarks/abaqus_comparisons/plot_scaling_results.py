"""
Generate publication-styled VUMAT bridge (P, T) scaling plots from CSV logs
produced by the unified benchmark sweep (`bridge_pt_unified.csv`) or legacy
`scaling_results.csv`.

Expected unified CSV columns:
  mesh_tier,nblock_local,mpi_ranks,omp_threads,rep,job_id,prep_s,fortran_s,wall_s,bridge_share_pct
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_TIME_METRICS = {"wall_s", "fortran_s", "prep_s"}
_MESH_TITLES = {
    "coarse": "Coarse Block",
    "fine": "Fine Block",
}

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


def load_bridge_rows(csv_path: Path) -> list[dict[str, float | int | str]]:
    """Load bridge timing rows compatible with unified and legacy CSV schemas."""
    rows: list[dict[str, float | int | str]] = []
    with csv_path.open("r", newline="") as f:
        for raw in csv.DictReader(f):
            mesh_val = raw.get("mesh_tier") or raw.get("mode") or "default"
            rep_val = raw.get("rep") or raw.get("n_steps") or "1"
            job_val = raw.get("job_id") or raw.get("model") or ""
            rows.append({
                "mesh_size": str(mesh_val).strip(),
                "nblock_local": int(float(raw["nblock_local"])),
                "mpi_ranks": int(float(raw["mpi_ranks"])),
                "omp_threads": int(float(raw["omp_threads"])),
                "rep": int(float(rep_val)),
                "job_id": str(job_val).strip(),
                "prep_s": float(raw["prep_s"]),
                "fortran_s": float(raw["fortran_s"]),
                "wall_s": float(raw["wall_s"]),
                "bridge_share_pct": float(raw["bridge_share_pct"]),
            })
    return rows


def _format_mesh_label(mesh_key: str) -> str:
    """Return display label for a mesh size key ('Coarse Block', 'Fine Block', etc.)."""
    key = mesh_key.strip().lower()
    if key in _MESH_TITLES:
        return _MESH_TITLES[key]
    return f"{mesh_key.strip().capitalize()} mesh"


def _build_pt_matrix(
    rows: list[dict[str, float | int | str]],
    metric: str = "wall_s",
) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """Build (P_sorted, T_sorted, mean_matrix, std_matrix) across repetitions."""
    p_vals = sorted({int(r["mpi_ranks"]) for r in rows})
    t_vals = sorted({int(r["omp_threads"]) for r in rows})
    mean_mat = np.full((len(p_vals), len(t_vals)), np.nan, dtype=np.float64)
    std_mat = np.full((len(p_vals), len(t_vals)), np.nan, dtype=np.float64)
    for i, p in enumerate(p_vals):
        for j, t in enumerate(t_vals):
            samples = [
                float(r[metric])
                for r in rows
                if int(r["mpi_ranks"]) == p and int(r["omp_threads"]) == t
            ]
            if samples:
                arr = np.asarray(samples, dtype=np.float64)
                mean_mat[i, j] = float(np.mean(arr))
                std_mat[i, j] = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return p_vals, t_vals, mean_mat, std_mat


def _plot_pt_lines(
    ax,
    p_vals: list[int],
    t_vals: list[int],
    mean_mat: np.ndarray,
    std_mat: np.ndarray,
    title: str,
    ylabel: str = "Wall time [s]",
    xaxis: str = "threads",
    log_y: bool = False,
) -> None:
    """Render (P, T) scaling line plots with error bars (one line per P or per T)."""
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    markers = ["o", "s", "^", "D", "v", "P"]

    if xaxis == "ranks":
        x_pos = np.arange(len(p_vals), dtype=np.float64)
        for j, t in enumerate(t_vals):
            y_means, y_stds = mean_mat[:, j], std_mat[:, j]
            valid = ~np.isnan(y_means)
            if np.any(valid):
                ax.errorbar(
                    x_pos[valid], y_means[valid], yerr=y_stds[valid],
                    fmt=f"{markers[j % len(markers)]}-", color=colors[j % len(colors)],
                    lw=1.3, ms=4.0, capsize=2.2, label=rf"$T = {t}$",
                )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(p) for p in p_vals])
        ax.set_xlabel(r"MPI ranks $P$")
    else:
        x_pos = np.arange(len(t_vals), dtype=np.float64)
        for i, p in enumerate(p_vals):
            y_means, y_stds = mean_mat[i, :], std_mat[i, :]
            valid = ~np.isnan(y_means)
            if np.any(valid):
                ax.errorbar(
                    x_pos[valid], y_means[valid], yerr=y_stds[valid],
                    fmt=f"{markers[i % len(markers)]}-", color=colors[i % len(colors)],
                    lw=1.3, ms=4.0, capsize=2.2, label=rf"$P = {p}$",
                )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(t) for t in t_vals])
        ax.set_xlabel(r"OpenMP threads $T$")

    if log_y:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=True, edgecolor="0.7")


def _plot_qp_speedup_curve(
    ax,
    rows: list[dict[str, float | int | str]],
    metric: str = "wall_s",
) -> None:
    """Render OpenMP thread speedup S(T) = t(T=1) / t(T) across per-rank quadrature counts."""
    t_vals = sorted({int(r["omp_threads"]) for r in rows})
    base_t = 1 if 1 in t_vals else t_vals[0]
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    markers = ["o", "s", "^", "D"]

    nqps_all = sorted({int(r["nblock_local"]) for r in rows})
    base_means, base_stds = {}, {}
    for nqp in nqps_all:
        vals = np.asarray(
            [float(r[metric]) for r in rows if int(r["omp_threads"]) == base_t and int(r["nblock_local"]) == nqp],
            dtype=np.float64,
        )
        if vals.size > 0:
            base_means[nqp] = float(np.mean(vals))
            base_stds[nqp] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0

    for idx, t in enumerate(t_vals):
        if t == base_t:
            continue
        sub_t = [r for r in rows if int(r["omp_threads"]) == t]
        nqps, sp_means, sp_stds = [], [], []
        for nqp in sorted({int(r["nblock_local"]) for r in sub_t}):
            if nqp not in base_means or base_means[nqp] <= 0.0:
                continue
            vals = np.asarray(
                [float(r[metric]) for r in sub_t if int(r["nblock_local"]) == nqp],
                dtype=np.float64,
            )
            if vals.size == 0:
                continue
            m_t = float(np.mean(vals))
            s_t = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            m_1 = base_means[nqp]
            s_1 = base_stds[nqp]
            sp = m_1 / m_t
            sp_err = sp * np.sqrt((s_1 / m_1) ** 2 + (s_t / m_t) ** 2)
            nqps.append(nqp)
            sp_means.append(sp)
            sp_stds.append(sp_err)

        ax.errorbar(
            nqps, sp_means, yerr=sp_stds, fmt=f"{markers[idx % len(markers)]}-",
            color=colors[idx % len(colors)], lw=1.3, ms=4.0, capsize=2.2,
            # label=rf"$S(T={t}) = t_{{T={base_t}}}/t_{{T={t}}}$",
            label=rf"$S(T={t})$",
        )
        ax.axhline(float(t), linestyle=":", color=colors[idx % len(colors)], lw=1.0, alpha=0.65)

    ax.set_xscale("log")
    ax.set_ylim(bottom=0.8)
    
    # ax.set_xlabel(r"Quadrature points per rank $N_{\mathrm{qp}}^{\mathrm{loc}}$")
    # ax.set_ylabel(rf"OpenMP speedup $S(T)$ (vs. $T={base_t}$)")
    # ax.set_title(r"(c) Thread Speedup Scaling ($P = 1$)")
    ax.set_xlabel(r"Local QPs $N_{\mathrm{qp}}^{\mathrm{loc}}$")
    ax.set_ylabel(rf"Speedup $S(T)$")
    ax.set_title(r"(c) Thread Speedup ($P = 1$)")
    
    ax.legend(loc="lower right", frameon=True, edgecolor="0.7")


def plot_bridge_matrices(
    csv_path: Path,
    out_dir: Path,
    metric: str = "wall_s",
    xaxis: str = "threads",
    log_y: bool | None = None,
) -> Path:
    """Plot side-by-side (P, T) line plots for coarse/Fine Block sizes and optional QP speedup curve."""
    rows = load_bridge_rows(csv_path)
    mesh_sizes = sorted({str(r["mesh_size"]) for r in rows})
    use_logy = (metric in _TIME_METRICS) if log_y is None else log_y

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "fig_bridge_pt_matrices.pdf"
    out_png = out_dir / "fig_bridge_pt_matrices.png"

    matrix_meshes = [m for m in ("coarse", "fine") if m in mesh_sizes] or ([m for m in mesh_sizes if m != "qp_curve"] or mesh_sizes)
    has_qp_curve = "qp_curve" in mesh_sizes
    n_panels = len(matrix_meshes) + (1 if has_qp_curve else 0)

    # fig, axes = plt.subplots(1, max(n_panels, 1), figsize=(4.5 * max(n_panels, 1), 3.4), constrained_layout=True)
    fig, axes = plt.subplots(1, max(n_panels, 1), figsize=(2.4 * max(n_panels, 1), 2.35), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    metric_labels = {
        "wall_s": "Wall time [s]",
        "fortran_s": "Fortran time [s]",
        "prep_s": "Prep time [s]",
        "bridge_share_pct": "Bridge prep share [%]",
    }
    mlabel = metric_labels.get(metric, metric)
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, mesh_key in enumerate(matrix_meshes):
        sub = [r for r in rows if str(r["mesh_size"]) == mesh_key]
        nblocks = sorted({int(r["nblock_local"]) for r in sub})
        nb_label = f" ($N_{{\\mathrm{{qp}}}}^{{\\mathrm{{loc}}}}={nblocks[0]}$)" if len(nblocks) == 1 else ""
        p_vals, t_vals, mean_mat, std_mat = _build_pt_matrix(sub, metric=metric)
        _plot_pt_lines(
            axes[idx], p_vals, t_vals, mean_mat, std_mat,
            title=f"{panel_tags[idx]} {_format_mesh_label(mesh_key)}{nb_label}",
            ylabel=mlabel, xaxis=xaxis, log_y=use_logy,
        )

    if has_qp_curve:
        qpc_rows = [r for r in rows if str(r["mesh_size"]) == "qp_curve"]
        _plot_qp_speedup_curve(axes[len(matrix_meshes)], qpc_rows, metric=metric)

    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot VUMAT bridge (P, T) scaling line plots.")
    parser.add_argument("--csv", type=Path, default=_ROOT / "output/abaqus_comparisons/bridge_pt_unified.csv", help="Input CSV with (P, T) bridge timing rows")
    parser.add_argument("--outdir", type=Path, default=_ROOT / "output/abaqus_comparisons", help="Directory for generated scaling matrix figures")
    parser.add_argument("--metric", type=str, default="wall_s", choices=("wall_s", "fortran_s", "prep_s", "bridge_share_pct"), help="Timing metric used to compute times and OpenMP speedups")
    parser.add_argument("--xaxis", type=str, default="threads", choices=("threads", "ranks"), help="Axis variable for (P, T) line plots: 'threads' (one line per P) or 'ranks' (one line per T)")
    parser.add_argument("--log-y", dest="log_y", action="store_true", default=None, help="Force logarithmic vertical scale on (P, T) time panels")
    parser.add_argument("--linear-y", dest="log_y", action="store_false", help="Force linear vertical scale on (P, T) time panels")
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"Bridge CSV not found yet: {args.csv}")
        return
    plot_bridge_matrices(csv_path=args.csv, out_dir=args.outdir, metric=args.metric, xaxis=args.xaxis, log_y=args.log_y)


if __name__ == "__main__":
    main()