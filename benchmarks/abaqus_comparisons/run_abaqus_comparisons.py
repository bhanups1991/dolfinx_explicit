"""
Run 1-to-1 Abaqus/Explicit companion job for Taylor Anvil (adiabatic C3D8 + BV)
and record wall-clock runtime and peak resident memory (RSS).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import resource
import subprocess
import sys
import time

_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CompanionCase:
    benchmark: str
    case_id: str
    elem_type: str
    vumat_lib: str
    inp_path: Path
    work_dir: Path


def default_companion_cases(repo_root: Path = _ROOT) -> list[CompanionCase]:
    inps_dir = repo_root / "benchmarks/abaqus_comparisons/inps"
    work_dir = repo_root / "output/abaqus_comparisons/abaqus_runs/taylor_adiab_c3d8_bv"
    return [
        CompanionCase(
            benchmark="Taylor Anvil (OFHC Copper, Adiabatic C3D8 + BV)",
            case_id="taylor_adiab_c3d8_bv",
            elem_type="C3D8",
            vumat_lib="src/materials/vumat_jc.f",
            inp_path=inps_dir / "taylor_adiab_c3d8_bv.inp",
            work_dir=work_dir,
        ),
    ]


def _max_rss_gb() -> float:
    rss_kb = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return rss_kb / (1024.0 * 1024.0)


def run_single_abaqus_job(
    case: CompanionCase,
    abaqus_cmd: str = "abaqus",
    cpus: int = 1,
    double_precision: str = "both",
    dry_run: bool = False,
) -> dict[str, object]:
    user_file = _ROOT / case.vumat_lib
    cmd = [
        abaqus_cmd,
        f"job={case.case_id}",
        f"input={case.inp_path}",
        f"user={user_file}",
        f"cpus={cpus}",
        f"double={double_precision}",
        "interactive",
    ]

    if dry_run:
        print("[DRY-RUN]", " ".join(cmd), f"(cwd={case.work_dir})")
        wall_s = 0.0
        peak_rss_gb = 0.0
        status = "dry_run"
    else:
        case.work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(case.work_dir), check=False)
        wall_s = time.perf_counter() - t0
        peak_rss_gb = _max_rss_gb()
        status = "ok" if proc.returncode == 0 else f"failed(rc={proc.returncode})"

    return {
        "solver": "abaqus_explicit",
        "benchmark": case.benchmark,
        "case_id": case.case_id,
        "elem_type": case.elem_type,
        "cpus": cpus,
        "wall_s": round(wall_s, 6),
        "peak_rss_gb": round(peak_rss_gb, 6),
        "status": status,
    }


def _append_summary_csv(out_csv: Path, row: dict[str, object]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists() or out_csv.stat().st_size == 0
    with out_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1-to-1 Abaqus/Explicit Taylor Anvil (adiabatic C3D8 + BV).")
    parser.add_argument("--abaqus-cmd", type=str, default="abaqus")
    parser.add_argument("--inp", type=Path, default=None, help="Optional explicit .inp deck path")
    parser.add_argument("--case-id", type=str, default=None, help="Optional Abaqus job/case identifier")
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional Abaqus working directory")
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--double", type=str, default="both")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-abaqus", action="store_true")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons/abaqus_runtime_summary.csv",
    )
    args = parser.parse_args()

    if not args.run_abaqus and not args.dry_run:
        print("Pass --dry-run to preview commands or --run-abaqus to execute jobs.", file=sys.stderr)
        sys.exit(2)

    if args.inp is not None:
        inp_resolved = args.inp if args.inp.is_absolute() else (_ROOT / args.inp)
        cid = args.case_id or inp_resolved.stem
        wdir = (
            (args.work_dir if args.work_dir.is_absolute() else (_ROOT / args.work_dir))
            if args.work_dir is not None
            else (_ROOT / "output/abaqus_comparisons/abaqus_runs" / cid)
        )
        cases = [
            CompanionCase(
                benchmark=f"Taylor Anvil ({cid})",
                case_id=cid,
                elem_type="C3D8",
                vumat_lib="src/materials/vumat_jc.f",
                inp_path=inp_resolved,
                work_dir=wdir,
            )
        ]
    else:
        cases = default_companion_cases(_ROOT)

    for case in cases:
        row = run_single_abaqus_job(
            case=case,
            abaqus_cmd=args.abaqus_cmd,
            cpus=args.cpus,
            double_precision=args.double,
            dry_run=args.dry_run,
        )
        print(
            f"{row['case_id']:24s} | {row['elem_type']:5s} | "
            f"wall={row['wall_s']} s | rss={row['peak_rss_gb']} GB | {row['status']}"
        )
        if args.run_abaqus:
            _append_summary_csv(args.out_csv, row)


if __name__ == "__main__":
    main()
