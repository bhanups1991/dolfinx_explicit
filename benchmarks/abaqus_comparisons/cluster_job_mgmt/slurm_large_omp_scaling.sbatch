#!/usr/bin/env bash
#SBATCH --job-name=dx_omp_large
#SBATCH --partition=standard
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3800M
#SBATCH --time=00:20:00
#SBATCH --output=output/cluster_job_outputs/dx_omp_large_%j.out
#SBATCH --error=output/cluster_job_outputs/dx_omp_large_%j.err

set -euo pipefail

REPO_DIR="/home/EnterUnivUserNameHere/work/dolfinx_explicit"
cd "${REPO_DIR}"
mkdir -p output/cluster_job_outputs output/abaqus_comparisons

module purge
module load gcc/13.1.0
module load openmpi/ucx/4.1.8_gcc_13.1.0_ucx_1.17.0_rdma_46.0_pmix4
module load fenicsx/test

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

OUT_CSV="output/abaqus_comparisons/scaling_large_omp.csv"
rm -f "${OUT_CSV}"

for nqp in 65536 262144; do
  for t in 1 2 4 8 16; do
    OMP_NUM_THREADS="${t}" mpirun --map-by ppr:1:node --bind-to none \
      python3 benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
      --mode scaling --model jc --n-qp-per-rank "${nqp}" --n-steps 200 \
      --out-csv "${OUT_CSV}"
  done
done