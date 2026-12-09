# dolfinx_explicit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOLFINx](https://img.shields.io/badge/DOLFINx-0.10.0-brightgreen.svg)](https://fenicsproject.org/)
<!-- Add Zenodo badge after tagging v0.10.0 -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24997074.svg)](https://doi.org/10.5281/zenodo.24997074)

**Open-source 3D finite-strain explicit solid dynamics solver and Abaqus-compatible Fortran `VUMAT` bridge for FEniCSx/DOLFINx (MPI + OpenMP).**

`dolfinx_explicit` couples a Total Lagrangian central-difference leapfrog solver in [FEniCSx/DOLFINx](https://fenicsproject.org/) and PETSc directly to unmodified, ABI-compliant Fortran Abaqus `VUMAT` subroutines via Fortran 2003 `iso_c_binding` and Python `ctypes`—requiring no C++ wrapper code or constitutive rewrites.

---

## Key Capabilities

- **Objective 2D/3D Finite-Strain Kinematics:** Total Lagrangian central-difference leapfrog (`NLGEOM=ON/OFF`) on `Quad4`, `Hex8`, and `Tet4` meshes with vectorized polar decomposition ($\mathbf{F} = \mathbf{R}\mathbf{U}$), Green–Naghdi co-rotational updates (plus optional Jaumann frame), and PK1 stress pull-back ($\mathbf{P} = J\boldsymbol{\sigma}\mathbf{F}^{-T}$).
- **Shock & Locking Stabilization:** Cell-wise $\bar{\mathbf{F}}$ volumetric projection for incompressible plasticity/hyperelasticity, Abaqus-style linear–quadratic bulk viscosity, row-sum lumped mass, and MPI-synchronized stretch-adaptive CFL stepping via $\lambda_{\min}(t)$.
- **Model-Agnostic Persistent-Buffer `VUMAT` Bridge:** Pre-allocated, Fortran-contiguous workspaces (`_VUMATWorkspace`) eliminate per-step heap allocations and execute standard double-precision Abaqus `VUMAT` routines directly from Python.
- **Hybrid MPI + OpenMP Execution:** Native DOLFINx MPI domain decomposition paired with bridge-level OpenMP `NBLOCK` sub-block chunking (`CHUNK=128`, `SCHEDULE(GUIDED)`) in `vumat_pywrap.f90`—parallelizing any thread-safe `VUMAT` without source-level OpenMP directives.
- **Bundled Constitutive Kernels:** Adiabatic Johnson–Cook $J_2$ viscoplasticity (`vumat_jc.f`), compressible Neo-Hookean hyperelasticity (`vumat_nh.f`), and rate-dependent Deshpande–Fleck / Perić crushable foam (`vumat_df.f`).
- **Automated Verification:** 36-test `pytest` suite auditing 2D/3D frame indifference, analytical PK1 tractions, constitutive robustness, discrete energy conservation, bit-for-bit OpenMP chunking invariance, guardrails, and machine-precision MPI-vs.-serial invariance ($\le 10^{-12}$).

---

## Quick Start

Requires an active FEniCSx/DOLFINx (`0.10.0`) environment (`dolfinx`, `ufl`, `mpi4py`, `petsc4py`, `numpy`) and `gfortran` with OpenMP support.

### 1. Install Editable Package

```bash
git clone https://github.com/bhanups1991/dolfinx_explicit.git
cd dolfinx_explicit
pip install -e . --no-build-isolation

```

### 2. Compile a Fortran `VUMAT` Shared Library

Compile any ABI-compliant `VUMAT` against `src/materials/vumat_pywrap.f90` using double-precision flags matching Abaqus/Explicit (`double=both`):

```bash
gfortran -O3 -fopenmp -fPIC -shared -ffixed-line-length-none -fdefault-real-8 -fdefault-double-8 \
  src/materials/vumat_pywrap.f90 src/materials/vumat_jc.f -o src/materials/libvumat_jc.so

```

*(Substitute `vumat_nh.f` or `vumat_df.f` to build `libvumat_nh.so` or `libvumat_df.so`.)*

### 3. Run the 3D Minimum Working Example (MPI)

```bash
OMP_NUM_THREADS=1 mpirun -n 4 python mwe.py

```

Expected output (`40 us` adiabatic OFHC copper bar impact, $\bar{\mathbf{F}}$ + bulk viscosity):

```text
t=40.0 us | KE=249.35 J | IE=221.88 J | PD=221.45 J | err=1.58e-02

```

### 4. Run the Verification Suite

```bash
pytest -v

```

---

## Architecture

| Module | Role |
| --- | --- |
| `mwe.py` | Self-contained 3D finite-strain OFHC copper impact MWE (`ExplicitDynamicsSolver` + `libvumat_jc.so`). |
| `src/solvers/explicit_driver.py` | High-level 2D/3D MPI-parallel driver (`ExplicitDynamicsSolver`) with pre-flight checks and adaptive CFL control. |
| `src/solvers/explicit_forces.py` | Cached UFL/PETSc internal-force assembly (`ExplicitForceAssembler`), lumped mass, $\bar{\mathbf{F}}$, bulk viscosity, and energy balance. |
| `src/solvers/kinematics.py` | Vectorized deformation gradient, polar decomposition, Green–Naghdi/Jaumann increments, PK1 pull-back, and $\lambda_{\min}$. |
| `src/materials/vumat_pywrap.f90` | Fortran 2003 `iso_c_binding` ABI layer and OpenMP `NBLOCK` sub-block chunking (`CHUNK=128`). |
| `src/materials/vumat_wrapper.py` | Python `ctypes` interface and cached Fortran-contiguous `_VUMATWorkspace` manager. |
| `src/materials/vumat_material.py` | Model-agnostic `VUMATMaterialModel` adapter and typed factories for bundled constitutive laws. |
| `src/materials/vumat_{jc,nh,df}.f` | Standalone Abaqus-compatible Fortran `VUMAT` subroutines (Johnson–Cook, Neo-Hookean, Deshpande–Fleck/Perić). |
| `benchmarks/` | 3D Taylor anvil, twisting column, clamped beam, and Abaqus/Explicit cluster scaling scripts (`slurm_bench_unified.sbatch`). |

---

## Included Benchmarks

Reproducible 3D scripts under `benchmarks/` validate the solver across distinct constitutive regimes and parallel workloads:

- **3D Taylor Anvil Impact (`vumat_jc.f`):** Adiabatic OFHC copper impact with $\bar{\mathbf{F}}$ locking mitigation, bulk viscosity, and `Abaqus/Explicit` comparison/MPI scaling scripts.
- **3D Hyperelastic Twisting Column (`vumat_nh.f`):** Large-rotation torsion and elastic recovery in the near-incompressible limit ($\nu = 0.495$).
- **3D Impulsively Loaded Clamped Beam (`vumat_jc.f`):** Finite-deflection elastoplastic bending and membrane stretching in Al 6061-T6.
- **Standalone `VUMAT` Bridge Microbenchmarks:** Hybrid MPI + OpenMP scaling sweeps across per-rank quadrature workloads.

Quantitative validation against experimental/analytical references and parallel scaling results are reported in the accompanying preprint.


---

## Citation

If you use `dolfinx_explicit` in your work, please cite this repository (see [`CITATION.cff`](CITATION.cff)) and the accompanying manuscript:

> B. P. Sharma and A. Gogulapati, *"dolfinx_explicit: An Open-Source 3D Explicit Finite-Strain Solver in DOLFINx with an Abaqus-Compatible VUMAT Bridge,"* Preprint, 2026.

---

## Authors & License

* **Bhanu Pratap Sharma** (Nantes Université, École Centrale Nantes, CNRS, GeM, UMR 6183) — [Google Sites](https://sites.google.com/view/bpsharmaiitb) · [GitHub Pages](https://bhanups1991.github.io/)
* **Abhijit Gogulapati** (Department of Aerospace Engineering, IIT Bombay)

Released under the **MIT License**. See [`LICENSE`](https://www.google.com/search?q=LICENSE) for details.