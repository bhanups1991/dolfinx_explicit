#!/usr/bin/env bash
#SBATCH --job-name=dx_sync_tab2
#SBATCH --partition=standard
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3800M
#SBATCH --time=00:20:00
#SBATCH --output=output/cluster_job_outputs/dx_sync_tab2_%j.out
#SBATCH --error=output/cluster_job_outputs/dx_sync_tab2_%j.err

set -euo pipefail

REPO_DIR="/home/EnterUnivUserNameHere/work/dolfinx_explicit"
cd "${REPO_DIR}"
mkdir -p output/cluster_job_outputs output/taylor_anvil_sync

load_dx_env() {
  module purge
  module load gcc/13.1.0
  module load openmpi/ucx/4.1.8_gcc_13.1.0_ucx_1.17.0_rdma_46.0_pmix4
  module load fenicsx/test
  module load gmsh/4.11.1_gnu

  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OMP_NUM_THREADS=1
  export OMP_PLACES=cores
  export OMP_PROC_BIND=close
  export PYTHONPATH="/opt/software/glicid/biblio_scientifiques/gmsh-4.11.1_gnu/lib64:${REPO_DIR}/src:${PYTHONPATH:-}"
}

load_dx_env

# Verify gmsh + dolfinx imports before launching MPI runs
python -c "import gmsh, dolfinx; print('Env OK:', 'dolfinx', dolfinx.__version__, 'gmsh', gmsh.__version__)"

# Locate benchmark driver script automatically
SCRIPT_PATH="benchmarks/abaqus_comparisons/taylor_anvil_3d_c3d8_bv.py"
if [[ ! -f "${SCRIPT_PATH}" ]]; then
  SCRIPT_PATH="$(find "${REPO_DIR}/benchmarks" -maxdepth 3 -name 'taylor_anvil_3d_c3d8_bv.py' -print -quit)"
fi
test -f "${SCRIPT_PATH}"
echo "Using script: ${SCRIPT_PATH}"

echo "=== Running Row 4: Adiabatic F-bar-Hex8 + BV (P=32, T=1) ==="
mpirun -n 32 --map-by ppr:32:node:PE=1 --bind-to core \
  python -u "${SCRIPT_PATH}" \
  --f-bar --outdir output/taylor_anvil_sync --history-name row4_fbar_bv.csv

echo "=== Running Row 2: Adiabatic Hex8 + BV (P=32, T=1) ==="
mpirun -n 32 --map-by ppr:32:node:PE=1 --bind-to core \
  python -u "${SCRIPT_PATH}" \
  --no-f-bar --outdir output/taylor_anvil_sync --history-name row2_hex8_bv.csv

echo "=== Table 2 Summary Metrics ==="
python -c "
import csv
for name in ['row2_hex8_bv.csv', 'row4_fbar_bv.csv']:
    with open(f'output/taylor_anvil_sync/{name}') as f:
        rows = list(csv.DictReader(f))
    last = rows[-1]
    Lf, Rf = float(last['L_m']) * 1e3, float(last['R_foot_m']) * 1e3
    max_err = max(float(r['energy_rel_err']) for r in rows)
    print(
        f'{name}: L_f={Lf:.4f} mm ({(Lf - 16.20) / 16.20 * 100:+.2f}%) | '
        f'R_f={Rf:.4f} mm ({(Rf - 6.75) / 6.75 * 100:+.2f}%) | '
        f'final_err={float(last[\"energy_rel_err\"]):.4e} | max_err={max_err:.4e}'
    )
"