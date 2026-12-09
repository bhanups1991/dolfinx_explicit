#!/usr/bin/env bash
#SBATCH --job-name=abq_taylor_c3d8_bv
#SBATCH --partition=standard
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3800M
#SBATCH --time=01:00:00
#SBATCH --output=output/cluster_job_outputs/abq_taylor_c3d8_bv_%j.out
#SBATCH --error=output/cluster_job_outputs/abq_taylor_c3d8_bv_%j.err

set -euo pipefail

MAX_CPUS=32
CPUS_REQ="${SLURM_CPUS_PER_TASK:-16}"
if (( CPUS_REQ > MAX_CPUS )); then
  echo "ERROR: Requested CPUs (${CPUS_REQ}) exceeds MAX_CPUS=${MAX_CPUS}" >&2
  exit 1
fi

REPO_DIR="/home/EnterUnivUserNameHere/work/dolfinx_explicit"
cd "${REPO_DIR}"
mkdir -p output/cluster_job_outputs output/abaqus_comparisons benchmarks/abaqus_comparisons/inps

module purge
module load intel/compiler/2023.1.0

if [[ ! -f benchmarks/abaqus_comparisons/inps/taylor_adiab_c3d8_bv.inp ]]; then
  module load gcc/13.1.0
  module load openmpi/ucx/4.1.8_gcc_13.1.0_ucx_1.17.0_rdma_46.0_pmix4
  module load fenicsx/test
  module load gmsh/4.11.1_gnu
  export PYTHONPATH="/opt/software/glicid/biblio_scientifiques/gmsh-4.11.1_gnu/lib64:${REPO_DIR}/src:${PYTHONPATH:-}"
  python3 benchmarks/abaqus_comparisons/generate_taylor_inps.py
fi

module load abaqus/6.25-gem
module load python/3.11.4

export I_MPI_HYDRA_BOOTSTRAP=ssh
export I_MPI_HYDRA_BOOTSTRAP_EXEC=ssh
export I_MPI_FABRICS=shm

python3 benchmarks/abaqus_comparisons/run_abaqus_comparisons.py \
  --run-abaqus \
  --cpus "${CPUS_REQ}" \
  --double both \
  --out-csv output/abaqus_comparisons/abaqus_runtime_summary.csv

abaqus python benchmarks/abaqus_comparisons/extract_taylor_odb.py
