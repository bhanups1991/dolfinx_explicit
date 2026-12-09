#!/usr/bin/env bash
#SBATCH --job-name=dx_taylor_c3d8_bv
#SBATCH --partition=standard
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3800M
#SBATCH --time=02:00:00
#SBATCH --output=output/cluster_job_outputs/dx_taylor_c3d8_bv_%j.out
#SBATCH --error=output/cluster_job_outputs/dx_taylor_c3d8_bv_%j.err

set -euo pipefail

MAX_CPUS=32
REPO_DIR="/home/EnterUnivUserNameHere/work/dolfinx_explicit"
cd "${REPO_DIR}"
mkdir -p output/cluster_job_outputs output/abaqus_comparisons

module purge
module load gcc/13.1.0
module load openmpi/ucx/4.1.8_gcc_13.1.0_ucx_1.17.0_rdma_46.0_pmix4
module load fenicsx/test
module load gmsh/4.11.1_gnu

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export PYTHONPATH="/opt/software/glicid/biblio_scientifiques/gmsh-4.11.1_gnu/lib64:${REPO_DIR}/src:${PYTHONPATH:-}"

run_and_log_dx() {
  local bench_label="$1"
  local mpi_p="$2"
  local omp_t="$3"
  local summary_csv="$4"
  shift 4

  if (( mpi_p * omp_t > MAX_CPUS )); then
    echo "ERROR: Requested P*T=$(( mpi_p * omp_t )) exceeds MAX_CPUS=${MAX_CPUS}" >&2
    exit 1
  fi

  export OMP_NUM_THREADS="${omp_t}"
  local t0 t1 wall_s
  t0=$(python3 -c "import time; print(time.perf_counter())")
  mpirun --map-by "ppr:${mpi_p}:node" --bind-to core python3 "$@"
  t1=$(python3 -c "import time; print(time.perf_counter())")
  wall_s=$(python3 -c "print(f'{${t1} - ${t0}:.6f}')")

  python3 - "${summary_csv}" "${bench_label}" "${mpi_p}" "${omp_t}" "${wall_s}" <<'PY'
import csv, sys
from pathlib import Path

path = Path(sys.argv[1])
row = {
    "solver": "dolfinx_explicit",
    "benchmark": sys.argv[2],
    "mpi_ranks": int(sys.argv[3]),
    "omp_threads": int(sys.argv[4]),
    "wall_s": float(sys.argv[5]),
}
write_header = not path.exists() or path.stat().st_size == 0
with path.open("a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row.keys()))
    if write_header:
        w.writeheader()
    w.writerow(row)
PY
}

STAGE="${1:-all}"
DX_SUMMARY="output/abaqus_comparisons/dolfinx_runtime_summary.csv"
SCALING_CSV="output/abaqus_comparisons/scaling_results.csv"

if [[ "${STAGE}" == "build" || "${STAGE}" == "all" ]]; then
  gfortran -O3 -fopenmp -fPIC -shared -ffixed-line-length-none -fdefault-real-8 -fdefault-double-8 \
    src/materials/vumat_pywrap.f90 src/materials/vumat_jc.f -o src/materials/libvumat_jc.so
fi

if [[ "${STAGE}" == "benchmark" || "${STAGE}" == "all" ]]; then
  run_and_log_dx "Taylor Anvil (OFHC Copper, Adiabatic C3D8 + BV)" 16 1 "${DX_SUMMARY}" benchmarks/abaqus_comparisons/taylor_anvil_3d_c3d8_bv.py
fi

if [[ "${STAGE}" == "bridge" || "${STAGE}" == "all" ]]; then
  OMP_NUM_THREADS=1 mpirun --map-by ppr:1:node --bind-to core \
    python3 benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
    --mode bridge --model jc --n-qp 8192 --n-steps 200 --out-csv "${SCALING_CSV}"
fi

if [[ "${STAGE}" == "scaling" || "${STAGE}" == "all" ]]; then
  for t in 1 2 4 8 16 32; do
    OMP_NUM_THREADS="${t}" mpirun --map-by ppr:1:node --bind-to core \
      python3 benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
      --mode scaling --model jc --n-qp-per-rank 8192 --n-steps 200 --out-csv "${SCALING_CSV}"
  done

  for p in 1 2 4 8 16 32; do
    OMP_NUM_THREADS=1 mpirun --map-by "ppr:${p}:node" --bind-to core \
      python3 benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
      --mode scaling --model jc --n-qp-per-rank 4096 --n-steps 200 --out-csv "${SCALING_CSV}"
  done

  for pair in "16 2" "8 4" "4 8"; do
    read -r p t <<< "${pair}"
    OMP_NUM_THREADS="${t}" mpirun --map-by "ppr:${p}:node" --bind-to core \
      python3 benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
      --mode scaling --model jc --n-qp-per-rank 4096 --n-steps 200 --out-csv "${SCALING_CSV}"
  done
fi
