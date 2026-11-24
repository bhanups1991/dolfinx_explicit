# dolfinx_explicit

**Explicit solid dynamics solver and Fortran Abaqus `VUMAT` bridge for FEniCSx/DOLFINx (MPI+OpenMP).**

`dolfinx_explicit` is a standalone downstream extension for [FEniCSx/DOLFINx](https://fenicsproject.org/) designed for large-deformation explicit solid dynamics. It provides a lightweight, zero-C++-glue interface (`iso_c_binding` + Python `ctypes`) that allows legacy or custom vectorized Fortran Abaqus `VUMAT` constitutive subroutines to run natively inside an MPI-parallel DOLFINx explicit central-difference loop.

---

## Key Features

- **Direct Abaqus `VUMAT` Interoperability:** Plug in standard Fortran `VUMAT` routines via pure Fortran `iso_c_binding` and Python `ctypes`—no C++ wrapper authoring or DSL rewrites required.
- **Hybrid MPI + OpenMP Parallelism:** Combines DOLFINx MPI mesh partitioning with OpenMP threading over vectorized quadrature-point blocks (`NBLOCK`).
- **Finite-Strain & Small-Strain Kinematics:** Supports both Total Lagrangian finite-strain (`finite_strain=True`, `NLGEOM=ON`) and infinitesimal-strain (`finite_strain=False`, `NLGEOM=OFF`) modes for 1-to-1 verification against Abaqus/Explicit.
- **Performance-Oriented DOLFINx Assembly:** Uses cached UFL/PETSc forms, `Quadrature` function spaces, ghost-safe `localForm()` updates, time-invariant lumped mass matrices, dynamic CFL time stepping, and discrete energy-balance monitoring.
- **Flagship Constitutive Model:** Includes a pressure- and rate-dependent Deshpande–Fleck / Perić viscoplastic crushable foam `VUMAT` alongside standard plasticity benchmarks.

---

## Formulation Overview

To preserve a strictly time-invariant lumped mass matrix $\mathbf{M}$ under large deformations, the explicit central-difference loop is formulated in the **Total Lagrangian (TL)** description on the reference configuration $\Omega_0$:

1. **Deformation Gradient:** Evaluate $\mathbf{F}_{n+1} = \mathbf{I} + \nabla_0 \mathbf{u}_{n+1}$ at quadrature points.
2. **Polar Decomposition:** Factor $\mathbf{F}_{n+1} = \mathbf{R}_{n+1}\mathbf{U}_{n+1}$ to populate `DEFGRAD*` and `STRETCH*`.
3. **Co-Rotational Strain Increment:** Pull back the midpoint rate-of-deformation increment into the Green–Naghdi co-rotational frame: $\Delta\hat{\boldsymbol{\varepsilon}} = \mathbf{R}_{n+1/2}^T \Delta\mathbf{d}\,\mathbf{R}_{n+1/2}$.
4. **`VUMAT` Stress Update:** Pass co-rotational `STRAININC`, `STRESSOLD`, and internal state variables to the compiled Fortran `VUMAT` to obtain $\hat{\boldsymbol{\sigma}}_{n+1}$ and `STATENEW`.
5. **Internal Force Assembly:** Push forward to spatial Cauchy stress $\boldsymbol{\sigma}_{n+1} = \mathbf{R}_{n+1}\hat{\boldsymbol{\sigma}}_{n+1}\mathbf{R}_{n+1}^T$, compute First Piola–Kirchhoff stress $\mathbf{P}_{n+1} = J_{n+1}\boldsymbol{\sigma}_{n+1}\mathbf{F}_{n+1}^{-T}$, and assemble on $\Omega_0$:
   $$\mathbf{f}_{\text{int}} = \int_{\Omega_0} \mathbf{P}_{n+1} : \nabla_0 \mathbf{v}\, d\Omega_0$$

---

## Repository Architecture

| File / Component | Responsibility |
| :--- | :--- |
| `scripts/explicit.py` | Top-level entry point configuring geometry, material properties, loading pulse, and simulation execution. |
| `src/solvers/simulation_explicit.py` | MPI-parallel central-difference leapfrog driver, dynamic CFL step control, and discrete energy-balance monitor. |
| `src/solvers/explicit_forces.py` | Cached UFL/PETSc forms, `Quadrature` spaces, ghost-safe `localForm()` force assembly, lumped mass, and vectorized energy integration. |
| `src/solvers/kinematics.py` | Deformation gradient $\mathbf{F}$, vectorized polar decomposition ($\mathbf{F}=\mathbf{R}\mathbf{U}$), co-rotational $\Delta\hat{\boldsymbol{\varepsilon}}$, and PK1 stress conversion. |
| `src/materials/vumat_wrapper.py` | Python `ctypes` bridge managing Fortran-contiguous buffers and Abaqus `VUMAT` array conventions. |
| `src/materials/vumat_pywrap.f90` | Fortran `iso_c_binding` ABI layer exposing standard `VUMAT` subroutines to C/Python. |
| `src/materials/vumat_profiled_latest.f` | Fortran Abaqus `VUMAT` constitutive kernel (Deshpande–Fleck / Perić viscoplastic foam). |
| `benchmarks/abaqus_benchmark.py` | Verification and Abaqus/Explicit comparison harness. |

### Project Structure

```text
dolfinx_explicit/
├── LICENSE
├── pyproject.toml
├── README.md
├── benchmarks/
│   └── abaqus_benchmark.py
├── scripts/
│   └── explicit.py
├── src/
│   ├── __init__.py
│   ├── materials/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── compile_vumat.sh
│   │   ├── df_finite_strain.py
│   │   ├── df_small_strain.py
│   │   ├── von_mises_bilinear.py
│   │   ├── vumat_profiled_latest.f
│   │   ├── vumat_pywrap.f90
│   │   └── vumat_wrapper.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── boundary_conditions.py
│   │   ├── config.py
│   │   ├── constants.py
│   │   ├── fem_fields.py
│   │   ├── mesh.py
│   │   ├── pulses.py
│   │   └── save_metadata.py
│   └── solvers/
│       ├── __init__.py
│       ├── explicit_forces.py
│       ├── kinematics.py
│       └── simulation_explicit.py
└── tests/
    ├── test_configs.py
    ├── test_finite_strain_single_element.py
    ├── test_kinematics.py
    ├── test_pulses.py
    ├── test_small_strain_single_element.py
    └── test_vumat_pure_shear.py

```

---

## Quick Start

> **Note:** This repository is under active development ahead of an accompanying preprint.

### 1. Compile the Fortran `VUMAT` Shared Library

```bash
bash src/materials/compile_vumat.sh
```

or compile directly from `src/materials/`

```bash
gfortran -O3 -fopenmp -fPIC -shared vumat_pywrap.f90 vumat_profiled_latest.f -o libvumat.so
```

### 2. Run the Verification Suite

```bash
pytest
```

### 3. Run an Explicit Simulation (MPI)

```bash
OMP_NUM_THREADS=2 mpirun -n 4 python3 scripts/explicit.py
```

---

## Development Roadmap

* [x] MPI-parallel explicit central-difference solver with cached DOLFINx/PETSc forms
* [x] Initial Fortran `iso_c_binding` + Python `ctypes` `VUMAT` bridge
* [x] Total Lagrangian finite-strain kinematics (`NLGEOM=ON`), dynamic CFL control, and single-element objectivity/loading tests
* [ ] Large-deformation structural verification against Abaqus/Explicit (`NLGEOM=ON` / `NLGEOM=OFF`)
* [ ] Model-agnostic `VUMAT` adapter, zero-copy buffer optimization, and `!$OMP PARALLEL DO` threading over `NBLOCK`
* [ ] Multi-model validation ($J_2$ plasticity + Deshpande–Fleck foam) and HPC MPI/OpenMP scaling benchmarks

---

## References

* Belytschko, T., Liu, W. K., Moran, B., & Elkhodary, K. (2014). *Nonlinear Finite Elements for Continua and Structures* (2nd ed.). Wiley.
* Deshpande, V. S., & Fleck, N. A. (2000). Isotropic constitutive models for metallic foams. *JMPS*, 48(6–7), 1253–1283.
* Holzapfel, G. A. (2000). *Nonlinear Solid Mechanics: A Continuum Approach for Engineering*. Wiley.
* Hughes, T. J. R., & Winget, J. (1980). Finite rotation effects in numerical integration of rate constitutive equations arising in large-deformation analysis. *IJNME*, 15(12), 1862–1867.
* Latyshev, A., Bleyer, J., Maurini, C., & Hale, J. S. (2025). Expressing general constitutive models in FEniCSx using external operators and algorithmic automatic differentiation. *JTCAM*.
* Perić, D. (1993). On a class of constitutive equations in viscoplasticity: Formulation and computational issues. *IJNME*, 36(8), 1365–1393.
* Rosenbusch, S. M., Diercks, P., Kindrachuk, V., & Unger, J. F. (2025). Integrating custom constitutive models into FEniCSx: A versatile approach and case studies. *Advances in Engineering Software*, 206, 103922.

---

## Author

**Bhanu Pratap Sharma, PhD**
- Academic Profile: [sites.google.com/view/bpsharmaiitb](https://sites.google.com/view/bpsharmaiitb)
- Research Website: [bhanups1991.github.io](https://bhanups1991.github.io/)

---

## License

MIT License. See `LICENSE` for details.
