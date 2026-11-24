# Information Flow Architecture: DOLFINx Explicit Solver to Fortran VUMAT

## 1. Overview

In `dolfinx_explicit`, the constitutive integration at each explicit time step $t_n \to t_{n+1} = t_n + \Delta t$ is delegated to a compiled, thread-safe Abaqus-compatible Fortran `VUMAT` subroutine. 

To achieve zero-copy performance and keep marshalling overhead below 5% of total wall-clock time, the data passes through a carefully orchestrated six-layer hierarchy:

```
[Level 1] Simulation Loop (scripts/explicit.py / ExplicitSolver)
    │
    ▼
[Level 2] Force Assembler & Kinematics (src/solvers/explicit_forces.py)
    │
    ▼
[Level 3] Material Model Adapter (src/materials/vumat_material.py)
    │
    ▼
[Level 4] C-ABI Marshalling Bridge (src/materials/vumat_wrapper.py)
    │
    ▼
[Level 5] Fortran ISO_C_BINDING Wrapper (src/materials/vumat_pywrap.f90)
    │
    ▼
[Level 6] OpenMP Material Kernel (src/materials/vumat_df.f)
```

---

## 2. Sequence Diagram

```
+--------------------+   +------------------------+   +--------------------+   +--------------------+   +--------------------+   +--------------------+
|  Simulation Loop   |   | ExplicitForceAssembler |   | VUMATMaterialModel |   |   vumat_wrapper    |   |    vumat_pywrap    |   |   VUMAT Kernel     |
| (scripts/explicit) |   |    (explicit_forces)   |   |  (vumat_material)  |   |  (vumat_wrapper)   |   |  (vumat_pywrap)    |   |     (vumat_df)     |
+--------------------+   +------------------------+   +--------------------+   +--------------------+   +--------------------+   +--------------------+
          |                          |                          |                          |                          |                          |
          | --- step(dt, t) -------> |                          |                          |                          |                          |
          |                          | -- compute kinematics -> |                          |                          |                          |
          |                          |   (deps, F_n, U_n, etc.) |                          |                          |                          |
          |                          |                          |                          |                          |                          |
          |                          | --- update_stress_... -> |                          |                          |                          |
          |                          |                          | --- vumat_update_block-> |                          |                          |
          |                          |                          |                          | -- copy to persistent -> |                          |
          |                          |                          |                          |    F-contiguous buffer   |                          |
          |                          |                          |                          |                          |                          |
          |                          |                          |                          | --- _lib.vumat_pywrap -> |                          |
          |                          |                          |                          |     (pass C pointers)    |                          |
          |                          |                          |                          |                          | -- C char -> FORTRAN --> |
          |                          |                          |                          |                          |    CHARACTER*80 string   |
          |                          |                          |                          |                          |                          |
          |                          |                          |                          |                          |                          | -- !$OMP PARALLEL DO -> |
          |                          |                          |                          |                          |                          |    (K = 1, NBLOCK)     |
          |                          |                          |                          |                          |                          | <- return stress, SDV - |
          |                          |                          |                          |                          |                          |
          |                          |                          |                          | <- return output views - |                          |
          |                          |                          |                          |                          |                          |
          |                          |                          | <- return stress, SDVs - |                          |                          |
          |                          |                          |                          |                          |                          |
          |                          | <- return stress, SDVs - |                          |                          |                          |
          |                          |                          |                          |                          |                          |
          |                          | -- assemble f_int -----> |                          |                          |                          |
          |                          |   (B^T * P * w * detJ)   |                          |                          |                          |
          |                          |                          |                          |                          |                          |
          | <- return f_int, state - |                          |                          |                          |                          |
```

---

## 3. Detailed Stage-by-Stage Breakdown

### Level 1: Simulation Driver Loop (`scripts/explicit.py`)
* **Role:** Orchestrates the central time integration loop (Central Difference / Velocity Verlet method).
* **Call:**
  ```python
  f_int, state = force_assembler.assemble_internal_forces(
      u_n=u_n, v_n=v_n, state_n=state_n, dt=dt, step_time=t, total_time=t
  )
  ```
* **Data Transferred:**
  * `u_n`, `v_n`: DOLFINx `Function` objects representing displacement and velocity fields.
  * `state_n`: Python `dict` containing numpy arrays for stress $\boldsymbol{\sigma}^n$, state variables $\mathbf{S}^n$, and internal energy $E_{\text{int}}^n$.
  * `dt`, `t`: Python scalar floats (`float64`).

---

### Level 2: Kinematics & Assembly (`src/solvers/explicit_forces.py`)
* **Role:** Evaluates cell quadrature kinematics and calls the material update.
* **Operations:**
  1. Computes local deformation gradients $\mathbf{F}_n, \mathbf{F}_{n+1}$ and polar decomposition $\mathbf{F} = \mathbf{R}\mathbf{U}$ via `src/solvers/kinematics.py`.
  2. Extracts Voigt-packed incremental strains $\Delta\boldsymbol{\varepsilon} \in \mathbb{R}^{N_{\text{block}} \times 6}$ or co-rotational rate $\Delta\hat{\boldsymbol{\varepsilon}}$.
* **Call:**
  ```python
  stress_new, state_new, ener_int_new, ener_inel_new = material_model.stress_and_state_update(
      straininc_voigt=deps_voigt,       # shape: (nblock, 6), dtype: float64
      stressold_voigt=stress_n,         # shape: (nblock, 6), dtype: float64
      stateold=statev_n,                # shape: (nblock, nstatev), dtype: float64
      enerinternold=ener_int_n,         # shape: (nblock,), dtype: float64
      enerinelasold=ener_inel_n,        # shape: (nblock,), dtype: float64
      density=rho_qp,                   # shape: (nblock,), dtype: float64
      dt=dt,                            # float
      steptime=step_time,               # float
      totaltime=total_time,             # float
      defgradold=F_n_packed,            # shape: (nblock, 9), optional
      defgradnew=F_np1_packed,          # shape: (nblock, 9), optional
      stretchold=U_n_packed,            # shape: (nblock, 6), optional
      stretchnew=U_np1_packed,          # shape: (nblock, 6), optional
  )
  ```

---

### Level 3: Material Adapter (`src/materials/vumat_material.py`)
* **Role:** Model-agnostic binder that holds VUMAT metadata and routes data to the wrapper.
* **Attributes Injected:**
  * `self.props`: `np.ndarray` of shape `(nprops,)`, `dtype=np.float64` (e.g., 17 material constants for Deshpande–Fleck foam).
  * `self.cmname`: `str` (e.g., `"AL_FOAM"` or `"JOHNSON_COOK"`).
  * `self.nstatev`: `int` (e.g., `24`).
* **Call:**
  ```python
  return vumat_update_block(
      props=self.props,
      straininc=straininc_voigt,
      stressold=stressold_voigt,
      stateold=stateold,
      enerinternold=enerinternold,
      enerinelasold=enerinelasold,
      density=density,
      dt=dt,
      steptime=steptime,
      totaltime=totaltime,
      cmname=self.cmname,
      ...
  )
  ```

---

### Level 4: Marshalling (Postman of Data) & Buffer Management (`src/materials/vumat_wrapper.py`)
* **Role:** Manages persistent C- and Fortran-contiguous buffers to prevent per-step heap allocations.
* **NOTE**: Contiguous buffers are temporary storage areas in memory made up of a single, unbroken sequence of adjacent memory addresses.
* **Another NOTE**: In a VUMAT, speed is everything. By keeping persistent buffers formatted for both C and Fortran, the wrapper guarantees zero dynamic memory allocation inside the hot time-stepping loop while ensuring both the Abaqus solver and the external material model read data at maximum cache efficiency.
* **One MORE**: Preventing Per-Step Heap Allocations: Dynamic heap allocation is slow and can cause thread contention in parallel (OpenMP/MPI) explicit simulations. Because explicit dynamics takes hundreds of thousands to millions of tiny time steps, allocating memory on every step adds massive overhead. Reusing persistent buffers eliminates this bottleneck.
* **Workspace Lookup:** Checks `_WORKSPACES` dictionary for a cached `_VUMATWorkspace(nblock, nstatev, fieldv)`.
* **In-Place Buffer Preparation (`np.copyto`):**
  * `ws.straininc`: `np.ndarray`, shape `(nblock, 6)`, `order="F"`, `dtype=float64`
  * `ws.stressold`: `np.ndarray`, shape `(nblock, 6)`, `order="F"`, `dtype=float64`
  * `ws.stateold`: `np.ndarray`, shape `(nblock, nstatev)`, `order="F"`, `dtype=float64`
  * `ws.density`: `np.ndarray`, shape `(nblock,)`, `dtype=float64`
* **ctypes Descriptors Updated:**
  * `ws.dt_c.value = float(dt)` (`ctypes.c_double`)
  * `cmname_c = ctypes.c_char_p(cmname.encode("ascii"))` (`ctypes.c_char_p`)
* **C-ABI Function Execution:**
  ```python
  _lib.vumat_pywrap(
      ctypes.byref(ws.nblock_c),      # POINTER(c_int)
      ctypes.byref(ws.ndir_c),        # POINTER(c_int)
      ctypes.byref(ws.nshr_c),        # POINTER(c_int)
      ctypes.byref(ws.nstatev_c),     # POINTER(c_int)
      ctypes.byref(ws.nfieldv_c),     # POINTER(c_int)
      ctypes.byref(ws.nprops_c),      # POINTER(c_int)
      ctypes.byref(ws.lanneal_c),     # POINTER(c_int)
      ctypes.byref(ws.steptime_c),    # POINTER(c_double)
      ctypes.byref(ws.totaltime_c),   # POINTER(c_double)
      ctypes.byref(ws.dt_c),          # POINTER(c_double)
      cmname_c,                       # c_char_p
      ws.coordmp,                     # ndpointer(F_CONTIGUOUS, float64)
      ws.charlength,                  # ndpointer(C_CONTIGUOUS, float64)
      props_vec,                      # ndpointer(C_CONTIGUOUS, float64)
      ws.density,                     # ndpointer(C_CONTIGUOUS, float64)
      ws.straininc,                   # ndpointer(F_CONTIGUOUS, float64)
      ws.relspininc,                  # ndpointer(F_CONTIGUOUS, float64)
      ws.tempold, ws.stretchold, ws.defgradold, ws.fieldold,
      ws.stressold, ws.stateold, ws.enerinternold, ws.enerinelasold,
      ws.tempnew, ws.stretchnew, ws.defgradnew, ws.fieldnew,
      ws.stressnew, ws.statenew, ws.enerinternnew, ws.enerinelasnew
  )
  ```

---

### Level 5: Fortran C-Binding Interface (`src/materials/vumat_pywrap.f90`)
* **Role:** Interoperability module using Fortran 2003 `iso_c_binding`.
* **Signature:**
  ```fortran
  subroutine vumat_pywrap(...) bind(C, name="vumat_pywrap")
      use iso_c_binding, only: c_char, c_null_char
      integer, intent(in) :: nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal
      real(8), intent(in) :: steptime, totaltime, dt
      character(kind=c_char), intent(in) :: cmname(*)
      ...
      real(8), intent(out) :: stressnew(nblock, ndir+nshr)
      real(8), intent(out) :: statenew(nblock, nstatev)
      real(8), intent(out) :: enerinternnew(nblock), enerinelasnew(nblock)
  ```
* **String Transformation:** Converts null-terminated C char array (`cmname(*)`) into space-padded Fortran string `CHARACTER(len=80) :: cmname_str`.
* **Zero-Copy Forwarding:** Direct call to `call VUMAT(...)` passing raw memory pointers.

---

### Level 6: Kernel Computation (`src/materials/vumat_df.f`)
* **Role:** Pure constitutive integration algorithm.
* **Execution:**
  ```fortran
  !$OMP PARALLEL DO DEFAULT(PRIVATE) SCHEDULE(GUIDED) &
  !$OMP& SHARED(NBLOCK, PROPS, DENSITY, DT, STRAININC, STRESSOLD, STATEOLD, STRESSNEW, STATENEW, ...)
  DO 100 K = 1, NBLOCK
      ! 1. Extract stressold(K, 1..6) and stateold(K, 1..NSTATEV)
      ! 2. Compute elastic predictor stress
      ! 3. Evaluate yield function f(sigma, state)
      ! 4. Perform return-mapping iterations (Newton-Raphson) if plastic
      ! 5. Write updated stressnew(K, 1..6), statenew(K, 1..NSTATEV), and energies
  100 CONTINUE
  !$OMP END PARALLEL DO
  ```

---

## 4. Complete Data Type & Memory Contiguity Matrix

| Layer / Interface Boundary | Variable / Argument | High-Level Type | Physical Type | Memory Layout / Flags |
| :--- | :--- | :--- | :--- | :--- |
| **Python Driver $\to$ Assembler** | `u_n`, `v_n` | `dolfinx.fem.Function` | C++ Vector / PETSc | Block Contiguous |
| | `state_n["stress"]` | `np.ndarray` | `float64` | C-Contiguous (`shape=(nblock,6)`) |
| **Assembler $\to$ Material Adapter**| `straininc_voigt` | `np.ndarray` | `float64` | C-Contiguous (`shape=(nblock,6)`) |
| | `dt`, `steptime` | `float` | `float64` | Scalar Value |
| **Adapter $\to$ Wrapper** | `props` | `np.ndarray` | `float64` | C-Contiguous (`shape=(nprops,)`) |
| | `cmname` | `str` | ASCII String | Python `str` object |
| **Wrapper Workspace (`_VUMATWorkspace`)** | `ws.straininc` | `np.ndarray` | `float64` | **Fortran-Contiguous** (`order="F"`) |
| | `ws.stressold` | `np.ndarray` | `float64` | **Fortran-Contiguous** (`order="F"`) |
| | `ws.stateold` | `np.ndarray` | `float64` | **Fortran-Contiguous** (`order="F"`) |
| | `ws.nblock_c` | `ctypes.c_int` | `int32` | C Scalar Box |
| | `cmname_c` | `ctypes.c_char_p` | `char*` | Null-Terminated Pointer |
| **Wrapper $\to$ Fortran C-Binding** | `straininc` | `_f64_array` | `double*` | Raw Pointer (`F_CONTIGUOUS`) |
| | `cmname` | `ctypes.c_char_p` | `char*` | Raw Pointer (`const char*`) |
| **Fortran Bridge $\to$ VUMAT Kernel** | `CMNAME_STR` | `CHARACTER(len=80)` | Fortran Character | Space-Padded Stack Array |
| | `STRESSNEW` | `REAL(8)` | `double*` | Column-Major Matrix Address |

---

## 5. Return Path & Stress Pull-Back Assembly

Once `VUMAT` finishes execution:
1. `vumat_pywrap.f90` returns control back to `_lib.vumat_pywrap` in `vumat_wrapper.py`.
2. `vumat_wrapper.py` returns views into `ws.stressnew`, `ws.statenew`, `ws.enerinternnew`, and `ws.enerinelasnew`.
3. `ExplicitForceAssembler` receives updated Cauchy stresses $\boldsymbol{\sigma}^{n+1}$ (or co-rotational Cauchy stresses $\hat{\boldsymbol{\sigma}}^{n+1}$).
4. If `finite_strain=True`, the co-rotational stress is pushed back to Second Piola-Kirchhoff $\mathbf{S}^{n+1}$ or First Piola-Kirchhoff $\mathbf{P}^{n+1} = \mathbf{F}^{n+1} \mathbf{S}^{n+1}$.
5. Spatial integration assembles the internal force vector:
   $$\mathbf{f}_{\text{int}}^{n+1} = \sum_{e} \int_{\Omega_0^e} \mathbf{B}_0^T \mathbf{P}^{n+1} \, \mathrm{d}\Omega_0$$

---

## 6. References & Standards

1. **Abaqus Subroutines Reference Guide (VUMAT Interface Specifications)**
   * *Dassault Systèmes SIMULIA, 2022.*
   * Documents the complete 33-argument list, ordering of direct/shear components ($11, 22, 33, 12, 23, 31$), and block processing semantics (`NBLOCK`).
2. **Fortran 2003 / 2018 Standard: `ISO_C_BINDING` Module**
   * *Metcalf, M., Reid, J., and Cohen, M., "Modern Fortran Explained," Oxford University Press, 2018.*
   * Details interoperability rules between C pointers and Fortran dummy arguments (`bind(C)`).
3. **NumPy C-API and Memory Layout Principles**
   * *Harris, C. R., et al., "Array programming with NumPy," Nature, 585, 357–362, 2020.*
   * Explains memory contiguity (`C_CONTIGUOUS` vs. `F_CONTIGUOUS`) and zero-copy pointer pass-through.
4. **Nonlinear Explicit Finite Element Method Architectures**
   * *Belytschko, T., Liu, W. K., Moran, B., and Elkhodary, K. I., "Nonlinear Finite Elements for Continua and Structures," 2nd ed., Wiley, 2014.*
   * Formulates co-rotational strain rate updates, stress transformations, and explicit time-integration stability limits.