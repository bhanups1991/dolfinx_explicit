"""
Generate publication-ready figures and LaTeX summary table for the
3D Taylor Anvil Impact benchmark from saved CSV histories.

Post-processing workflow:
  1. Data Ingestion (load_runs):
     Reads time-history CSV logs produced by `benchmarks/taylor_anvil.py` across
     four constitutive and kinematic ablation configurations:
       - Isothermal Hex8 (baseline J2/Johnson-Cook without thermal softening)
       - Adiabatic Hex8 + BV (thermal softening + linear/quadratic bulk viscosity)
       - Adiabatic F-bar-Hex8 (thermal softening + cell-wise F-bar projection)
       - Adiabatic F-bar-Hex8 + BV (full production formulation)
  2. Geometry Evolution Figure (plot_geometry_evolution):
     Plots transient axial shortening L(t) and anvil-foot radial mushrooming R_f(t)
     against Johnson & Holmquist (1988) experimental targets (L_f = 16.20 mm,
     R_f = 6.75 mm), exporting `fig_taylor_geometry`.
  3. Discrete Energy Balance Figure (plot_energy_balance):
     Plots the kinetic/internal/plastic energy partition (KE, IE, PD, KE + IE)
     for the primary F-bar + BV run alongside logarithmic relative energy conservation
     error |KE + IE - KE_0| / KE_0 across all runs, exporting `fig_taylor_energy`.
  4. Quantitative Ablation Table (write_latex_table):
     Computes terminal dimensions (L_f, R_f), percentage errors relative to
     Johnson & Holmquist (1988), and peak discrete energy conservation errors,
     writing `paper/tables/tab_taylor_anvil_ablation.tex`.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from postprocessing.plot_style import PALETTE, apply_paper_style, save_figure

# --- 1. Experimental benchmark targets and ablation run registry ---
# Experimental targets (Johnson & Holmquist, 1988)
L_EXP_MM = 16.20
R_EXP_MM = 6.75

RUNS = [
    {
        "label": r"Isothermal $\mathrm{Hex8}$",
        "csv": Path("output/taylor_anvil/taylor_anvil_history_isotherm.csv"),
        "color": PALETTE["blue"],
        "ls": "--",
    },
    {
        "label": r"Adiabatic $\mathrm{Hex8}$ + BV",
        "csv": Path("output/taylor_anvil/taylor_anvil_history_adiabatic_bv.csv"),
        "color": PALETTE["orange"],
        "ls": "-.",
    },
    {
        "label": r"Adiabatic $\bar{\mathbf{F}}\text{-Hex8}$",
        "csv": Path("output/taylor_anvil/taylor_anvil_history_adiabatic_fbar.csv"),
        "color": PALETTE["green"],
        "ls": ":",
    },
    {
        "label": r"Adiabatic $\bar{\mathbf{F}}\text{-Hex8}$ + BV",
        "csv": Path("output/taylor_anvil/taylor_anvil_history_adiabatic_fbar_bv.csv"),
        "color": PALETTE["vermilion"],
        "ls": "-",
    },
]


def load_runs(runs):
    """
    Load available Taylor Anvil simulation CSV histories into memory.

    Method:
      Iterates over the configured ablation entries, checks whether each CSV path
      exists on disk, parses it into a pandas DataFrame, and attaches the DataFrame
      under the `"df"` key (skipping missing files with a console notice).

    Parameters
    ----------
    runs : list[dict]
        Configuration dictionaries containing `"label"`, `"csv"`, `"color"`, and `"ls"`.

    Returns
    -------
    list[dict]
        Subset of run configurations augmented with loaded `"df"` DataFrames.
    """
    # --- Parse existing CSV time-history files ---
    loaded = []
    for cfg in runs:
        if cfg["csv"].exists():
            df = pd.read_csv(cfg["csv"])
            loaded.append({**cfg, "df": df})
        else:
            print(f"Skipping missing file: {cfg['csv']}")
    return loaded


def plot_geometry_evolution(loaded, out_dir: Path) -> None:
    """
    Plot transient axial shortening L(t) and radial foot mushrooming R_f(t).

    Method:
      Creates a 2-panel side-by-side figure comparing simulated cylinder length
      (Panel a) and impact-face radius (Panel b) in millimeters against horizontal
      reference lines for the Johnson & Holmquist (1988) post-mortem measurements.

    Outputs
    -------
    Saves `fig_taylor_geometry` (PDF and companion formats) inside `out_dir`.
    """
    # --- 1. Initialize 2-panel geometry figure and plot ablation trajectories ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)

    for run in loaded:
        df = run["df"]
        t_us = df["t_s"] * 1e6
        ax1.plot(t_us, df["L_m"] * 1e3, color=run["color"], ls=run["ls"], label=run["label"])
        ax2.plot(t_us, df["R_foot_m"] * 1e3, color=run["color"], ls=run["ls"], label=run["label"])

    # --- 2. Overlay experimental reference lines and format axes ---
    ax1.axhline(L_EXP_MM, color=PALETTE["black"], ls=":", lw=1.2, label=f"Exp. ({L_EXP_MM:.2f} mm)")
    ax2.axhline(R_EXP_MM, color=PALETTE["black"], ls=":", lw=1.2, label=f"Exp. ({R_EXP_MM:.2f} mm)")

    ax1.set_xlabel(r"Time $t$ ($\mu$s)")
    ax1.set_ylabel(r"Cylinder length $L(t)$ (mm)")
    ax1.set_title(r"(a) Axial shortening")
    ax1.legend(loc="upper right")

    ax2.set_xlabel(r"Time $t$ ($\mu$s)")
    ax2.set_ylabel(r"Foot radius $R_f(t)$ (mm)")
    ax2.set_title(r"(b) Radial mushrooming")
    ax2.legend(loc="lower right")

    # --- 3. Export publication figure ---
    save_figure(fig, out_dir / "fig_taylor_geometry")


def plot_energy_balance(loaded, out_dir: Path) -> None:
    """
    Plot discrete energy partition and relative energy conservation error.

    Method:
      - Panel (a): Plots KE, IE, plastic dissipation PD, and total mechanical energy
        KE + IE over 0 -> 80 us for the primary (`loaded[-1]`) adiabatic F-bar + BV run.
      - Panel (b): Plots semilogarithmic relative energy balance error
        |KE + IE - KE_0| / KE_0 (clipped below at 1e-12) across all loaded runs.

    Outputs
    -------
    Saves `fig_taylor_energy` (PDF and companion formats) inside `out_dir`.
    """
    # --- 1. Panel (a): Energy partition of the primary (adiabatic F-bar + BV) run ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)

    primary = loaded[-1]
    df_p = primary["df"]
    t_us = df_p["t_s"] * 1e6
    ax1.plot(t_us, df_p["KE_J"], color=PALETTE["blue"], label=r"Kinetic ($KE$)")
    ax1.plot(t_us, df_p["IE_J"], color=PALETTE["vermilion"], label=r"Internal ($IE$)")
    ax1.plot(t_us, df_p["PD_J"], color=PALETTE["green"], ls="--", label=r"Plastic ($PD$)")
    ax1.plot(t_us, df_p["KE_J"] + df_p["IE_J"], color=PALETTE["black"], ls=":", label=r"Total ($KE+IE$)")
    ax1.set_xlabel(r"Time $t$ ($\mu$s)")
    ax1.set_ylabel(r"Energy (J)")
    ax1.set_title(r"(a) Discrete energy partition")
    ax1.legend(loc="center right")

    # --- 2. Panel (b): Relative energy conservation error across all runs ---
    for run in loaded:
        df = run["df"]
        ax2.semilogy(df["t_s"] * 1e6, df["energy_rel_err"].clip(lower=1e-12),
                     color=run["color"], ls=run["ls"], label=run["label"])
    ax2.set_xlabel(r"Time $t$ ($\mu$s)")
    ax2.set_ylabel(r"$|KE + IE - KE_0| / KE_0$")
    ax2.set_title(r"(b) Discrete energy balance error")
    ax2.legend(loc="lower right")

    # --- 3. Export publication figure ---
    save_figure(fig, out_dir / "fig_taylor_energy")


def write_latex_table(loaded, out_path: Path) -> None:
    """
    Generate a booktabs LaTeX ablation table comparing final Taylor Anvil metrics.

    Method:
      Extracts final-step length L_f (mm) and mushroom radius R_f (mm) from each
      run's DataFrame, computes signed relative percentage errors against Johnson &
      Holmquist (1988), records the peak discrete energy conservation error, and
      writes a self-contained LaTeX `table` environment (`tab:taylor_anvil_ablation`).

    Parameters
    ----------
    loaded : list[dict]
        Loaded run dictionaries containing `"label"` and `"df"`.
    out_path : Path
        Destination `.tex` file path (parent directories created if absent).
    """
    # --- 1. Assemble LaTeX table preamble and booktabs header ---
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{3D Taylor Anvil Impact (OFHC Copper, $v_0 = 190\,\text{m/s}$, $t_{\text{end}} = 80\,\mu\text{s}$): comparison against Johnson \& Holmquist (1988).}",
        r"\label{tab:taylor_anvil_ablation}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{} l c c c c c @{}}",
        r"\toprule",
        r"Configuration & $L_f$ (mm) & Err.\ $L_f$ (\%) & $R_f$ (mm) & Err.\ $R_f$ (\%) & Max Energy Err. \\",
        r"\midrule",
    ]

    # --- 2. Populate rows for each numerical configuration ---
    for run in loaded:
        df = run["df"]
        L_f = df["L_m"].iloc[-1] * 1e3
        R_f = df["R_foot_m"].iloc[-1] * 1e3
        err_L = (L_f - L_EXP_MM) / L_EXP_MM * 100.0
        err_R = (R_f - R_EXP_MM) / R_EXP_MM * 100.0
        max_e = df["energy_rel_err"].max()
        lines.append(
            f"{run['label']} & {L_f:.2f} & {err_L:+.2f} & {R_f:.2f} & {err_R:+.2f} & {max_e:.2e} \\\\"
        )

    # --- 3. Append experimental reference row and write LaTeX file ---
    lines += [
        r"\midrule",
        f"Experiment (Johnson \\& Holmquist, 1988) & {L_EXP_MM:.2f} & --- & {R_EXP_MM:.2f} & --- & --- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    # --- Execute post-processing pipeline for figures and LaTeX table ---
    apply_paper_style()
    loaded = load_runs(RUNS)
    fig_dir = Path("paper/figures/taylor_anvil")
    plot_geometry_evolution(loaded, fig_dir)
    plot_energy_balance(loaded, fig_dir)
    write_latex_table(loaded, Path("paper/tables/tab_taylor_anvil_ablation.tex"))
    print(f"Saved figures to {fig_dir}")