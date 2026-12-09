```markdown
# Benchmark Plotting Commands

Run inside (`.../dolfinx_explicit/`):

---

## 1. End-to-End MPI Strong Scaling & Amdahl Fit (`plot_e2e_scaling.py`)
Generates 3-panel figures (`fig_e2e_scaling_<tier>.{pdf,png}`) with wall-clock time, speedup $S(P)$ against ideal linear and fitted Amdahl's law curves, and parallel efficiency $E(P)$:

```bash
python3 benchmarks/abaqus_comparisons/plot_e2e_scaling.py \
  --csv output/abaqus_comparisons/e2e_unified.csv \
  --outdir output/abaqus_comparisons \
  --tier coarse

python3 benchmarks/abaqus_comparisons/plot_e2e_scaling.py \
  --csv output/abaqus_comparisons/e2e_unified.csv \
  --outdir output/abaqus_comparisons \
  --tier fine
```

---

## 2. VUMAT Bridge $(P, T)$ Heatmaps & QP Curve (`plot_scaling_results.py`)

Generates `fig_bridge_pt_matrices.{pdf,png}` from `bridge_pt_unified.csv`:

```bash
python3 benchmarks/abaqus_comparisons/plot_scaling_results.py \
  --csv output/abaqus_comparisons/bridge_pt_unified.csv \
  --outdir output/abaqus_comparisons \
  --metric wall_s
```
---

## 3. Taylor Anvil Physics Validation (`plot_taylor_comparison.py`)

Generates `fig_taylor_adiab_c3d8_bv_comparison.{pdf,png}` comparing axial shortening $L(t)$ and foot radius $R_f(t)$ against Abaqus/Explicit and Johnson & Holmquist (1988):

```bash
python3 benchmarks/abaqus_comparisons/plot_taylor_comparison.py
```