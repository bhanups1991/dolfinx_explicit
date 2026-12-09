#!/usr/bin/env bash
#SBATCH --job-name=dx_abq_unified
#SBATCH --partition=standard
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3800M
#SBATCH --time=10:00:00
#SBATCH --output=output/cluster_job_outputs/dx_abq_unified_%j.out
#SBATCH --error=output/cluster_job_outputs/dx_abq_unified_%j.err

set -euo pipefail

MAX_CPUS=32
REPO_DIR="/home/EnterUnivUserNameHere/work/dolfinx_explicit"
cd "${REPO_DIR}"
mkdir -p output/cluster_job_outputs output/abaqus_comparisons benchmarks/abaqus_comparisons/inps

load_dx_env() {
  # Base toolchain & FEniCSx / Gmsh environment (matching working dolfinx sbatch)
  module purge
  module load gcc/13.1.0
  module load openmpi/ucx/4.1.8_gcc_13.1.0_ucx_1.17.0_rdma_46.0_pmix4
  module load fenicsx/test
  module load gmsh/4.11.1_gnu

  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OMP_PLACES=cores
  export OMP_PROC_BIND=close
  export PYTHONPATH="/opt/software/glicid/biblio_scientifiques/gmsh-4.11.1_gnu/lib64:${REPO_DIR}/src:${PYTHONPATH:-}"
}

load_abq_env() {
  # Switch into Intel + Abaqus environment for Abaqus/Explicit
  module purge
  module load intel/compiler/2023.1.0
  module load abaqus/6.25-gem
  module load python/3.11.4
  export I_MPI_HYDRA_BOOTSTRAP=ssh
  export I_MPI_HYDRA_BOOTSTRAP_EXEC=ssh
  export I_MPI_FABRICS=shm
}


# ---
# HELPER FUNCTIONS TO MAKE THE BATCH SCRIPT RESTART FRIENDLY 
# ---
# Return 0 if a matching e2e row already exists in E2E_CSV, else 1
has_e2e_row() {
  local csv_path="$1" tier="$2" tend="$3" solver="$4" p="$5" t="$6" rep="$7"
  if [[ ! -f "${csv_path}" ]]; then
    return 1
  fi
  python3 - "${csv_path}" "${tier}" "${tend}" "${solver}" "${p}" "${t}" "${rep}" <<'PY'
import csv, sys
path, tier, tend, solver, p, t, rep = sys.argv[1:]
try:
    tend_f = float(tend)
except ValueError:
    tend_f = None
with open(path, "r", newline="") as f:
    for row in csv.DictReader(f):
        if row.get("mesh_tier") != tier or row.get("solver") != solver:
            continue
        if str(row.get("mpi_ranks")) != str(p) or str(row.get("omp_threads")) != str(t) or str(row.get("rep")) != str(rep):
            continue
        if tend_f is not None:
            try:
                if abs(float(row.get("t_end_s", "")) - tend_f) > 1e-18:
                    continue
            except ValueError:
                continue
        sys.exit(0)
sys.exit(1)
PY
}

# Return 0 if a matching bridge row already exists in BRIDGE_CSV, else 1
has_bridge_row() {
  local csv_path="$1" tier="$2" nqp_local="$3" p="$4" t="$5" rep="$6"
  if [[ ! -f "${csv_path}" ]]; then
    return 1
  fi
  python3 - "${csv_path}" "${tier}" "${nqp_local}" "${p}" "${t}" "${rep}" <<'PY'
import csv, sys
path, tier, nqp_local, p, t, rep = sys.argv[1:]
with open(path, "r", newline="") as f:
    for row in csv.DictReader(f):
        if (
            row.get("mesh_tier") == tier
            and str(row.get("nblock_local")) == str(nqp_local)
            and str(row.get("mpi_ranks")) == str(p)
            and str(row.get("omp_threads")) == str(t)
            and str(row.get("rep")) == str(rep)
        ):
            sys.exit(0)
sys.exit(1)
PY
}





# Load base toolchain & FEniCSx / Gmsh environment
load_dx_env

# Ensure both coarse (80 us) and fine (20 us) Abaqus input decks exist
if [[ ! -f "benchmarks/abaqus_comparisons/inps/taylor_adiab_c3d8_bv.inp" || ! -f "benchmarks/abaqus_comparisons/inps/taylor_adiab_c3d8_bv_fine20us.inp" ]]; then
  python3 benchmarks/abaqus_comparisons/generate_taylor_inps.py --tier all
fi

# Ensure compiled Fortran VUMAT library is up to date
gfortran -O3 -fopenmp -fPIC -shared -ffixed-line-length-none -fdefault-real-8 -fdefault-double-8 \
  src/materials/vumat_pywrap.f90 src/materials/vumat_jc.f -o src/materials/libvumat_jc.so



# output data paths and number of repetitions ot report mean values (accounting for server load fluctualtions)
E2E_CSV="output/abaqus_comparisons/e2e_unified.csv"
BRIDGE_CSV="output/abaqus_comparisons/bridge_pt_unified.csv"
N_REPS=3



if [[ ! -f "${E2E_CSV}" ]]; then
  echo "mesh_tier,t_end_s,cells,qps,solver,mpi_ranks,omp_threads,rep,job_id,wall_s" > "${E2E_CSV}"
fi
if [[ ! -f "${BRIDGE_CSV}" ]]; then
  echo "mesh_tier,nblock_local,mpi_ranks,omp_threads,rep,job_id,prep_s,fortran_s,wall_s,bridge_share_pct" > "${BRIDGE_CSV}"
fi





run_dx_e2e() {
  local tier="$1" nrad="$2" nax="$3" tend="$4" p="$5" t="$6" rep="$7"
  local cells=$((3 * nrad * nrad * nax))
  local qps=$((cells * 8))
  local t0 t1 elapsed_s hist_flag

  if (( p * t > MAX_CPUS )); then
    echo "ERROR: P*T=$((p * t)) exceeds MAX_CPUS=${MAX_CPUS}" >&2
    exit 1
  fi


  if has_e2e_row "${E2E_CSV}" "${tier}" "${tend}" "dolfinx_explicit" "${p}" "${t}" "${rep}"; then
    echo "[SKIP] dolfinx_explicit tier=${tier} t_end=${tend} P=${p} T=${t} rep=${rep} already in ${E2E_CSV}"
    return 0
  fi


  # Write history CSV on P=1 rep=1 only so repetitions do not overwrite it
  if [[ "${p}" -eq 1 && "${rep}" -eq 1 ]]; then
    hist_flag="--history-name dolfinx_taylor_${tier}_c3d8_bv_history.csv"
  else
    hist_flag="--no-history"
  fi

  export OMP_NUM_THREADS="${t}"
  t0=$(python3 -c "import time; print(time.perf_counter())")
  # shellcheck disable=SC2086
  mpirun -np "${p}" --map-by "ppr:${p}:node:PE=${t}" --bind-to core \
    python3 benchmarks/abaqus_comparisons/taylor_anvil_3d_c3d8_bv.py \
      --n-rad "${nrad}" --n-ax "${nax}" --t-end "${tend}" --f-bar ${hist_flag}
  t1=$(python3 -c "import time; print(time.perf_counter())")
  elapsed_s=$(python3 -c "print(f'{${t1} - ${t0}:.6f}')")
  echo "${tier},${tend},${cells},${qps},dolfinx_explicit,${p},${t},${rep},${SLURM_JOB_ID},${elapsed_s}" >> "${E2E_CSV}"
}




# define main caller for running abaqus exlicit end to end, full simulation
run_abq_e2e() {
  local tier="$1" inp_path="$2" tend="$3" cells="$4" qps="$5" cpus="$6" rep="$7"
  local t0 t1 elapsed_s case_id work_dir

  if (( cpus > MAX_CPUS )); then
    echo "ERROR: CPUS=${cpus} exceeds MAX_CPUS=${MAX_CPUS}" >&2
    exit 1
  fi


  if has_e2e_row "${E2E_CSV}" "${tier}" "${tend}" "abaqus_explicit" "${cpus}" 1 "${rep}"; then
    echo "[SKIP] abaqus_explicit tier=${tier} t_end=${tend} CPUs=${cpus} rep=${rep} already in ${E2E_CSV}"
    return 0
  fi



  case_id="taylor_${tier}_p${cpus}_r${rep}"
  work_dir="output/abaqus_comparisons/abaqus_runs/${case_id}"

  t0=$(python3 -c "import time; print(time.perf_counter())")
  python3 benchmarks/abaqus_comparisons/run_abaqus_comparisons.py \
    --run-abaqus \
    --inp "${inp_path}" \
    --case-id "${case_id}" \
    --work-dir "${work_dir}" \
    --cpus "${cpus}" \
    --double both \
    --out-csv "output/abaqus_comparisons/abaqus_runtime_summary.csv"
  t1=$(python3 -c "import time; print(time.perf_counter())")
  elapsed_s=$(python3 -c "print(f'{${t1} - ${t0}:.6f}')")
  echo "${tier},${tend},${cells},${qps},abaqus_explicit,${cpus},1,${rep},${SLURM_JOB_ID},${elapsed_s}" >> "${E2E_CSV}"

  # Extract reference history CSV on P=1 rep=1 and remove temporary Abaqus scratch files
  if [[ "${cpus}" -eq 1 && "${rep}" -eq 1 && -f "${work_dir}/${case_id}.odb" ]]; then
    abaqus python benchmarks/abaqus_comparisons/extract_taylor_odb.py \
      --odb "${work_dir}/${case_id}.odb" \
      --out-csv "output/abaqus_comparisons/abaqus_taylor_${tier}_c3d8_bv_history.csv"
  fi
  rm -rf "${work_dir}"
}




# define main caller for running vumat bridge level timing checks. done on synthetic data.
# avoids conflating timing information from running the full end to end simulation pipeline which includes mesh generation, force assembly etc.
run_bridge_cell() {
  local tier="$1" nqp_local="$2" p="$3" t="$4" rep="$5"
  local tmp_csv
  tmp_csv=$(mktemp)

  if (( p * t > MAX_CPUS )); then
    echo "ERROR: P*T=$((p * t)) exceeds MAX_CPUS=${MAX_CPUS}" >&2
    exit 1
  fi

  if has_bridge_row "${BRIDGE_CSV}" "${tier}" "${nqp_local}" "${p}" "${t}" "${rep}"; then
    echo "[SKIP] bridge tier=${tier} nqp_local=${nqp_local} P=${p} T=${t} rep=${rep} already in ${BRIDGE_CSV}"
    rm -f "${tmp_csv}"
    return 0
  fi

  export OMP_NUM_THREADS="${t}"
  mpirun -np "${p}" --map-by "ppr:${p}:node:PE=${t}" --bind-to core \
    python3 benchmarks/abaqus_comparisons/benchmark_scaling_bridge.py \
      --mode scaling --model jc --n-qp-per-rank "${nqp_local}" --n-steps 200 \
      --out-csv "${tmp_csv}"

  python3 - "${tmp_csv}" "${BRIDGE_CSV}" "${tier}" "${rep}" "${SLURM_JOB_ID}" <<'PY'
import csv, sys
tmp_p, out_p, tier, rep, jid = sys.argv[1:]
with open(tmp_p, "r", newline="") as f:
    rows = list(csv.DictReader(f))
last = rows[-1]
with open(out_p, "a", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        tier,
        last["nblock_local"],
        last["mpi_ranks"],
        last["omp_threads"],
        rep,
        jid,
        last["prep_s"],
        last["fortran_s"],
        last["wall_s"],
        last["bridge_share_pct"],
    ])
PY
  rm -f "${tmp_csv}"
}



# dolfinx_explicit MPI RUNS


# Coarse mesh end-to-end sweep (dolfinx_explicit):
# Processors in {1,2,4,8,16,32}, Threads=1, repetition in {1,2,3}, 
# t_end=80e-6 s (3,456 cells / 27,648 QPs)
for p in 1 2 4 8 16 32; do
  for rep in $(seq 1 "${N_REPS}"); do
    run_dx_e2e "coarse" 6 32 "80e-6" "${p}" 1 "${rep}"
  done
done





# Fine mesh end-to-end sweep (dolfinx_explicit):
# Processors in {4,8,16,32}, Threads=1, repetition in {1,2,3}, 
# t_end=20e-6 s (27,648 cells / 221,184 QPs). <-- using less total time (t_end) to avoid prolonged runs on the server blocking licenses
# what we need is just the performance comparison of the 2 solvers. (will increase to 40e-6 if found that its fast)
# NOTE: startting with a min of 4 processors because the corase mesh run itself took ~1 hour and ~0.5 hour per repetition when run with 1 and 2 processors (totalling 4.5 hours just for this)
# will define the speedups and efficiency using P=4 as the baseline. Should be acceptable. Will run with P=1,2 if reviewer asks for it. 
for p in 4 8 16 32; do
  for rep in $(seq 1 "${N_REPS}"); do
    run_dx_e2e "fine" 12 64 "20e-6" "${p}" 1 "${rep}"
  done
done





# Standalone VUMAT bridge (Processors, Threads) matrices

# 2 matrix heatmap plots to be built from this (or line plots with error bars will be nice)
# one for small number of QuadraturePoints/rank and other for large numebr of QuadraturePoints/rank
# recall that an individual check with slurm_large_omp.sbatch showed that openMP speed up shows only at large number of quadrature points or large meshes basically
# this can also be the case by the way if the constitutive update is that of a complex material
for p in 1 2 4 8; do
  for t in 1 2 4; do
    for rep in $(seq 1 "${N_REPS}"); do
      run_bridge_cell "coarse" 1728 "${p}" "${t}" "${rep}"
      run_bridge_cell "fine" 65536 "${p}" "${t}" "${rep}"
    done
  done
done


# record timing information for the standalone VUMAT bridge starting from coarse-like 1,728 QPs/rank up to fine-like 65,536 QPs/rank)
# doing this for fixed P=1 and different Thread counts T in {1, 2, 4} to identify the OpenMP crossover threshold
# this is anyway cheap to compute (takes a few minutes to finish, so no harm in adding an extra result that gives us clear idea of when OpenMP gains start kicking in)
QP_SWEEP_LOCAL=(1728 2588 3876 5806 8695 13024 19506 29215 43756 65536)
for nqp in "${QP_SWEEP_LOCAL[@]}"; do
  for t in 1 2 4; do
    for rep in $(seq 1 "${N_REPS}"); do
      run_bridge_cell "qp_curve" "${nqp}" 1 "${t}" "${rep}"
    done
  done
done





# ABAQUS EXPLICIT MPI RUNS

# Switch once into Intel + Abaqus environment to avoid repeated module purges
load_abq_env

# Coarse mesh end-to-end sweeps (Abaqus/Explicit):
for p in 1 2 4 8 16 32; do
  for rep in $(seq 1 "${N_REPS}"); do
    run_abq_e2e "coarse" "benchmarks/abaqus_comparisons/inps/taylor_adiab_c3d8_bv.inp" "80e-6" 3456 27648 "${p}" "${rep}"
  done
done

# Fine mesh end-to-end sweeps (Abaqus/Explicit):
# NOTE: using the same P=4 starting point to avoid long running times and blocking server cores. same reason as stated above for dolfinx_explicit.
for p in 4 8 16 32; do
  for rep in $(seq 1 "${N_REPS}"); do
    run_abq_e2e "fine" "benchmarks/abaqus_comparisons/inps/taylor_adiab_c3d8_bv_fine20us.inp" "20e-6" 27648 221184 "${p}" "${rep}"
  done
done
