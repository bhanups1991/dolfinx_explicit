"""
Compare history CSVs between dolfinx_explicit and Abaqus/Explicit for Taylor Anvil
(adiabatic C3D8 + BV).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]


def load_history_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file (missing header): {path}")

        columns: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in reader.fieldnames:
                val = row.get(name, "")
                if val is not None and val.strip() != "":
                    columns[name].append(float(val))

    return {k: np.asarray(v, dtype=np.float64) for k, v in columns.items()}


def _find_time_column(data: dict[str, np.ndarray], explicit_col: str | None) -> str:
    if explicit_col and explicit_col in data:
        return explicit_col
    for candidate in ("t_s", "t", "time"):
        if candidate in data:
            return candidate
    raise KeyError(f"Could not find time column in CSV columns: {list(data.keys())}")


def compare_histories(
    fenics_path: Path,
    abaqus_path: Path,
    cols: list[str],
    time_col: str | None = None,
) -> dict[str, dict[str, float]]:
    f_data = load_history_csv(fenics_path)
    a_data = load_history_csv(abaqus_path)
    t_f = f_data[_find_time_column(f_data, time_col)]
    t_a = a_data[_find_time_column(a_data, time_col)]

    order = np.argsort(t_a)
    t_a_sorted = t_a[order]

    metrics: dict[str, dict[str, float]] = {}
    for col in cols:
        if col not in f_data or col not in a_data:
            raise KeyError(f"Column '{col}' missing in FEniCSx or Abaqus CSV.")

        a_interp = np.interp(t_f, t_a_sorted, a_data[col][order])
        diff = f_data[col] - a_interp

        denom_l2 = max(float(np.linalg.norm(a_interp)), 1.0e-12)
        denom_inf = max(float(np.max(np.abs(a_interp))), 1.0e-12)
        metrics[col] = {
            "rel_l2": float(np.linalg.norm(diff)) / denom_l2,
            "rel_linf": float(np.max(np.abs(diff))) / denom_inf,
            "final_dx": float(f_data[col][-1]),
            "final_abq": float(a_interp[-1]),
        }

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare DOLFINx and Abaqus Taylor Anvil CSVs.")
    parser.add_argument(
        "--fenics",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons/dolfinx_taylor_adiab_c3d8_bv_history.csv",
    )
    parser.add_argument(
        "--abaqus",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons/abaqus_taylor_adiab_c3d8_bv_history.csv",
    )
    parser.add_argument("--time-col", type=str, default="t_s")
    parser.add_argument(
        "--cols",
        nargs="+",
        default=["L_m", "R_foot_m", "KE_J", "IE_J"],
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons/taylor_adiab_c3d8_bv_metrics.csv",
    )
    args = parser.parse_args()

    metrics = compare_histories(
        fenics_path=args.fenics,
        abaqus_path=args.abaqus,
        cols=args.cols,
        time_col=args.time_col,
    )

    print(f"Comparison: {args.fenics.name} (DX) vs {args.abaqus.name} (Abaqus)")
    for col, m in metrics.items():
        print(
            f"  {col:14s} | rel_L2={m['rel_l2']:.3e} | rel_Linf={m['rel_linf']:.3e} | "
            f"final_DX={m['final_dx']:.4e} | final_ABQ={m['final_abq']:.4e}"
        )

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["column", "rel_l2", "rel_linf", "final_dx", "final_abq"])
            for col, m in metrics.items():
                writer.writerow([col, m["rel_l2"], m["rel_linf"], m["final_dx"], m["final_abq"]])
        print(f"Wrote summary metrics to {args.out_csv}")


if __name__ == "__main__":
    main()
