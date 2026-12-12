"""General-purpose 2D/3D finite-strain explicit dynamics driver for DOLFINx + VUMAT."""

from typing import Optional, Sequence
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh
from dolfinx.fem import petsc

from preprocessing.fem_fields import FieldBuilder
from solvers.explicit_forces import ExplicitForceAssembler


class SolverInstabilityError(RuntimeError):
    """Raised when runtime quantities (energies, stretches, or stresses) become unstable or non-finite."""


def _deformed_cell_centroid(domain, cell_idx: int, u_vec: Optional[np.ndarray] = None) -> str:
    """
    Format reference or deformed centroid coordinates for a local cell index on the owning rank.
    Falls back gracefully if displacement field array is unavailable.
    """
    try:
        # Retrieve geometry DOFs belonging to the local cell
        gdofs = np.asarray(domain.geometry.dofmap[int(cell_idx)], dtype=np.int32).ravel()
        if gdofs.size == 0:
            return "(n/a)"
        gdim = domain.geometry.dim
        coords = domain.geometry.x[gdofs, :gdim].copy()

        # Add nodal displacement contribution if a local/global displacement array is provided
        if u_vec is not None and u_vec.size >= gdofs.max() * gdim + gdim:
            u_2d = np.asarray(u_vec, dtype=np.float64).reshape(-1, gdim)
            coords = coords + u_2d[gdofs, :gdim]

        centroid = coords.mean(axis=0)
        return "(" + ", ".join(f"{val:.3e}" for val in centroid) + ")"
    except Exception:
        return "(n/a)"


def run_preflight_checks(
    *,
    domain,
    material,
    material_model=None,
    f_bar: bool = False,
    bulk_viscosity: bool = False,
    nlgeom: bool = True,
    dt_init: Optional[float] = None,
    dt_crit_est: Optional[float] = None,
    lumped_mass: Optional[np.ndarray] = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """
    Execute pre-flight setup and stability checks before entering the explicit time loop.
    Emits clear MPI rank-0 warnings with actionable suggestions, and raises ValueError
    on clearly invalid material/mass configurations.
    """
    warnings_list: list[str] = []
    errors_list: list[str] = []

    # 1. Validate core material constants (density, Young's modulus, Poisson's ratio)
    rho = getattr(material, "rho", None)
    E = getattr(material, "E", None)
    nu = getattr(material, "nu", None)

    if rho is not None and (not np.isfinite(rho) or rho <= 0.0):
        errors_list.append(
            f"[ABORT][preflight] Invalid density rho={rho}. "
            "Suggestion: set material.rho > 0 before running."
        )
    if E is not None and (not np.isfinite(E) or E <= 0.0):
        errors_list.append(
            f"[ABORT][preflight] Invalid Young's modulus E={E}. "
            "Suggestion: set material.E > 0 before running."
        )
    if nu is not None and (not np.isfinite(nu) or abs(nu) >= 0.5):
        errors_list.append(
            f"[ABORT][preflight] Invalid Poisson's ratio nu={nu} (|nu| must be < 0.5). "
            "Suggestion: set -1.0 < material.nu < 0.5."
        )

    # 2. Validate VUMAT props and nstatev if material_model exposes them
    if material_model is not None:
        props = getattr(material_model, "props", None)
        nstatev = getattr(material_model, "nstatev", None)
        if props is not None:
            props_arr = np.asarray(props, dtype=np.float64)
            if props_arr.size > 0 and not np.all(np.isfinite(props_arr)):
                errors_list.append(
                    "[ABORT][preflight] Non-finite entry detected in VUMAT material props. "
                    "Suggestion: inspect material_model.props for NaN/Inf values."
                )
        if nstatev is not None and int(nstatev) < 0:
            errors_list.append(
                f"[ABORT][preflight] Negative nstatev={nstatev}. "
                "Suggestion: set nstatev >= 0."
            )

    # 3. Check lumped mass positivity across all MPI ranks
    if lumped_mass is not None:
        m_arr = np.asarray(lumped_mass, dtype=np.float64)
        local_min_m = float(np.min(m_arr)) if m_arr.size > 0 else np.inf
        global_min_m = float(comm.allreduce(local_min_m, op=MPI.MIN))
        if not np.isfinite(global_min_m) or global_min_m <= 0.0:
            errors_list.append(
                f"[ABORT][preflight] Non-positive lumped mass detected (min_mass={global_min_m:.3e}). "
                "Suggestion: verify density rho > 0, mesh element volumes, and boundary/mass assembly."
            )

    # 4. Check cell topology + F-bar locking caveat and near-incompressible Poisson's ratio
    cell_name = domain.ufl_cell().cellname() if domain is not None else ""
    if f_bar and cell_name == "tetrahedron":
        warnings_list.append(
            "[WARN][preflight] f_bar=True is enabled on a tetrahedron (Tet4) mesh. "
            "Suggestion: constant-per-tet F_bar can over-constrain coarse or skewed tets; "
            "validate against refined Tet4 or Hex8 meshes."
        )

    if nu is not None and np.isfinite(nu) and nu >= 0.45:
        if not f_bar or not bulk_viscosity:
            warnings_list.append(
                f"[WARN][preflight] Near-incompressible nu={nu:.3f} with f_bar={f_bar} and "
                f"bulk_viscosity={bulk_viscosity}. Suggestion: enable f_bar=True (on Hex8/Quad4) "
                "and bulk_viscosity=True to mitigate volumetric locking and shock oscillations."
            )

    # 5. Check nlgeom flag and initial dt vs. estimated critical CFL time step
    if not nlgeom:
        warnings_list.append(
            "[WARN][preflight] nlgeom=False is set. "
            "Suggestion: enable nlgeom=True if finite strains or large rotations are expected."
        )

    if (
        dt_init is not None
        and dt_crit_est is not None
        and np.isfinite(dt_init)
        and np.isfinite(dt_crit_est)
        and dt_crit_est > 0.0
    ):
        ratio = float(dt_init) / float(dt_crit_est)
        if ratio > 1.0:
            warnings_list.append(
                f"[WARN][preflight] Prescribed dt={dt_init:.3e} s exceeds estimated critical CFL "
                f"limit dt_crit={dt_crit_est:.3e} s ({ratio:.2f}x). "
                f"Suggestion: use dynamic CFL stepping or set dt <= {0.7 * dt_crit_est:.3e} s."
            )

    # Synchronize errors and warnings across MPI ranks and report cleanly on rank 0
    any_error = int(comm.allreduce(1 if errors_list else 0, op=MPI.LOR))
    if comm.rank == 0:
        for w in warnings_list:
            print(w)

    if any_error:
        origin = int(comm.allreduce(comm.rank if errors_list else comm.size, op=MPI.MIN))
        first_err = errors_list[0] if (comm.rank == origin and errors_list) else ""
        err_msg = comm.bcast(first_err, root=origin) if origin < comm.size else "[ABORT][preflight] Pre-flight validation failed."
        raise ValueError(err_msg)


def check_runtime_instability(
    *,
    step: int,
    t: float,
    ke: Optional[float],
    ie: Optional[float],
    initial_energy: float = 0.0,
    ext_work: float = 0.0,
    drift_limit: float = 0.25,
    lambda_min: Optional[float] = None,
    lambda_min_warn_threshold: float = 0.25,
    stress_arr: Optional[np.ndarray] = None,
    domain=None,
    u_vec: Optional[np.ndarray] = None,
    offending_cell_local: int = -1,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """
    MPI-safe runtime check for non-finite values, runaway energy drift, and extreme
    stretch collapse (lambda_min). Keeps normal steps lightweight via scalar reductions.
    """
    # Check finiteness of available energy scalars and optional stress array
    ke_ok = (ke is None) or np.isfinite(ke)
    ie_ok = (ie is None) or np.isfinite(ie)
    work_ok = np.isfinite(ext_work)
    stress_ok = (stress_arr is None) or (stress_arr.size == 0) or bool(np.all(np.isfinite(stress_arr)))

    local_nonfinite = int(not (ke_ok and ie_ok and work_ok and stress_ok))
    global_nonfinite = int(comm.allreduce(local_nonfinite, op=MPI.LOR))

    # Compute relative energy balance drift when both KE and IE are available
    local_blowup = 0
    rel_drift = 0.0
    if ke is not None and ie is not None:
        total_e = ke + ie
        expected_e = initial_energy + ext_work
        if abs(expected_e) > 1e-12:
            rel_drift = abs(total_e - expected_e) / abs(expected_e)
            local_blowup = int(np.isfinite(rel_drift) and rel_drift > drift_limit)
        else:
            denom = max(abs(total_e), 1.0)
            rel_drift = abs(total_e) / denom
            local_blowup = int(np.isfinite(rel_drift) and rel_drift > drift_limit and denom > 1.0)
    global_blowup = int(comm.allreduce(local_blowup, op=MPI.LOR))

    if global_nonfinite or global_blowup:
        # Gather location details from the first rank that observed an issue (or rank 0)
        has_loc = int(local_nonfinite or local_blowup) and (domain is not None) and (offending_cell_local >= 0)
        origin = comm.allreduce(comm.rank if has_loc else comm.size, op=MPI.MIN)
        loc_str = ""
        if origin < comm.size:
            raw_loc = (
                f"rank={origin}, cell={offending_cell_local}, x={_deformed_cell_centroid(domain, offending_cell_local, u_vec)}"
                if comm.rank == origin
                else ""
            )
            loc_str = comm.bcast(raw_loc, root=origin)

        reason = (
            "Non-finite (NaN/Inf) state/energy"
            if global_nonfinite
            else f"Runaway energy drift (rel_drift={rel_drift:.3e} > {drift_limit})"
        )
        ke_str = f"{ke:.3e}" if ke is not None else "n/a"
        ie_str = f"{ie:.3e}" if ie is not None else "n/a"
        loc_suffix = f" at {loc_str}" if loc_str else ""
        err_msg = (
            f"[ABORT][driver] {reason} at step={step}, t={t:.3e} s "
            f"(KE={ke_str}, IE={ie_str}){loc_suffix}. "
            "Suggestion: lower CFL (e.g., 0.3-0.5), enable bulk viscosity, "
            "and verify boundary conditions, loads, and mesh quality."
        )
        err_msg = comm.bcast(err_msg if comm.rank == 0 else "", root=0)
        raise SolverInstabilityError(err_msg)

    # Optional minimum stretch warning (checked only when lambda_min is supplied)
    if lambda_min is not None and np.isfinite(lambda_min):
        global_lam_min = float(comm.allreduce(float(lambda_min), op=MPI.MIN))
        if global_lam_min < lambda_min_warn_threshold and comm.rank == 0:
            loc_str = (
                f", cell={offending_cell_local}, x={_deformed_cell_centroid(domain, offending_cell_local, u_vec)}"
                if (domain is not None and offending_cell_local >= 0)
                else ""
            )
            print(
                f"[WARN][driver] Severe local compression (lambda_min={global_lam_min:.3f} < "
                f"{lambda_min_warn_threshold:.3f}) at step={step}, t={t:.3e} s{loc_str}. "
                "Suggestion: tighten CFL safety factor and verify bulk viscosity is enabled."
            )


class ExplicitDynamicsSolver:
    """High-level explicit central-difference driver with zero MPI/PETSc boilerplate."""

    def __init__(
        self,
        domain,
        material,
        constitutive_model,
        nlgeom: bool = True,
        f_bar: bool = True,
        bulk_viscosity: bool = True,
        b1: float = 0.06,
        b2: float = 1.2,
        stress_rate: str = "green_naghdi",
        dirichlet_bcs=None,
        v0=None,
        facet_tags=None,
    ):
        # Store communicator, mesh, material parameters, and kinematic/model flags
        self.comm = domain.comm
        self.domain = domain
        self.material = material
        self.model = constitutive_model
        self.nlgeom = nlgeom

        # Build cell-to-facet connectivity and fallback empty facet tags if omitted
        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_connectivity(fdim, tdim)
        if facet_tags is None:
            empty = np.array([], dtype=np.int32)
            facet_tags = mesh.meshtags(domain, fdim, empty, empty)

        # Initialize FEM function spaces, displacement field, and cached force forms
        self.fields = FieldBuilder(domain, finite_strain=nlgeom)
        self.fields.build()
        self.u = fem.Function(self.fields.V, name="u")

        self.assembler = ExplicitForceAssembler(
            domain, facet_tags, self.fields, constitutive_model, material,
            f_bar=f_bar, bulk_viscosity=bulk_viscosity, b1=b1, b2=b2, stress_rate=stress_rate
        )
        self.assembler.build_cached_forms(self.u)

        # Extract rank-local DOF ownership slice, lumped mass, and coordinates
        bs = self.fields.V.dofmap.index_map_bs
        self.n_loc = self.fields.V.dofmap.index_map.size_local
        self.n_own = self.n_loc * bs
        self.m_own = self.assembler.m_array[:self.n_own]
        self.coords = self.fields.V.tabulate_dof_coordinates()[:self.n_loc]

        # Build constrained DOF indices from list of (component, predicate(coords))
        fixed = []
        for comp, pred in (dirichlet_bcs or []):
            nodes = np.where(pred(self.coords))[0]
            fixed.append(nodes * bs + comp)
        self.fixed_dofs = np.unique(np.concatenate(fixed)) if fixed else np.array([], dtype=np.int64)

        # Initial velocity field with constrained DOFs zeroed
        v_init = v0(self.coords) if callable(v0) else np.zeros((self.n_loc, bs), dtype=np.float64)
        self.v_init = np.asarray(v_init, dtype=np.float64).reshape(-1)
        self.v_init[self.fixed_dofs] = 0.0

        # Allocate quadrature-point VUMAT state arrays across local cells
        n_cells = domain.topology.index_map(tdim).size_local
        n_qp = self.assembler.n_qp
        self.state = {
            "stress": np.zeros((n_cells, n_qp, 6), dtype=np.float64),
            "statev": np.zeros((n_cells, n_qp, constitutive_model.nstatev), dtype=np.float64),
            "enerintern": np.zeros((n_cells, n_qp), dtype=np.float64),
            "enerinelas": np.zeros((n_cells, n_qp), dtype=np.float64),
            "density": np.full((n_cells, n_qp), material.rho, dtype=np.float64),
        }

    def run(self, t_end: float, cfl: float = 0.5, dt: float | None = None, sample_every: int = 25):
        # Compute global minimum characteristic length and baseline wave time step
        h_loc = float(np.min(self.assembler.L_e_cells)) if self.assembler.L_e_cells.size else np.inf
        h_min = self.comm.allreduce(h_loc, op=MPI.MIN)
        c_d = float(getattr(self.assembler, "c_d", 1.0))
        dt_wave_crit = (h_min / c_d) if (np.isfinite(h_min) and c_d > 0.0) else None

        if dt is None:
            dt_base = cfl * h_min / c_d
        else:
            dt_base = float(dt)

        # Initialize staggered half-step velocity and reference kinetic energy
        v_half = self.v_init.copy()
        ke0 = self.comm.allreduce(0.5 * float(np.dot(self.m_own, v_half * v_half)), op=MPI.SUM)

        t, step, dt_prev = 0.0, 0, dt_base
        history = []

        # Run pre-flight setup and stability checks once before entering the explicit time loop
        run_preflight_checks(
            domain=self.domain,
            material=self.material,
            material_model=self.model,
            f_bar=bool(getattr(self.assembler, "f_bar", False)),
            bulk_viscosity=bool(getattr(self.assembler, "bulk_viscosity", False)),
            nlgeom=bool(self.nlgeom),
            dt_init=dt_base,
            dt_crit_est=dt_wave_crit,
            lumped_mass=self.m_own,
            comm=self.comm,
        )

        tol_ = 1e-15 * max(1.0, t_end)
        while t < t_end - tol_:
            # Adapt time step by minimum stretch when dt is automatic; cap at remaining horizon
            lam_min: Optional[float] = None
            if dt is None:
                lam_min = float(self.comm.allreduce(self.assembler.lambda_min_local, op=MPI.MIN))
                dt_cur = min(dt_base * max(lam_min, 0.1), t_end - t)
            else:
                dt_cur = min(dt_base, t_end - t)

            # Advance displacements and enforce homogeneous Dirichlet BCs across ghosts
            self.u.x.array[:self.n_own] += dt_cur * v_half
            self.u.x.array[self.fixed_dofs] = 0.0
            self.u.x.scatter_forward()

            # Update time, constitutive stresses, and assembled internal force vector
            t += dt_cur
            step += 1
            
            self.assembler._current_step = step
            self.assembler._current_t = t
            
            self.assembler.update_stress_with_vumat(
                dt=dt_cur, constitutive_state=self.state, steptime=t, totaltime=t
            )

            with self.assembler.f_int.localForm() as loc:
                loc.set(0.0)
            petsc.assemble_vector(self.assembler.f_int, self.assembler.internal_form)
            self.assembler.f_int.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
            )

            # Central-difference acceleration and leapfrog velocity update
            a = -self.assembler.f_int.array[:self.n_own] / self.m_own
            a[self.fixed_dofs] = 0.0

            v_sync = v_half + 0.5 * dt_cur * a
            v_half = v_half + 0.5 * (dt_prev + dt_cur) * a
            v_half[self.fixed_dofs] = 0.0
            dt_prev = dt_cur

            # Record energy diagnostics at first step, periodic sample interval, or final step
            ke_cur: Optional[float] = None
            ie_cur: Optional[float] = None
            if step == 1 or step % sample_every == 0 or t >= t_end - tol_:
                ke_cur = self.comm.allreduce(0.5 * float(np.dot(self.m_own, v_sync * v_sync)), op=MPI.SUM)
                ie_cur, pd, _, _ = self.assembler.compute_internal_energy(self.state)
                err = abs((ke_cur + ie_cur) - ke0) / max(ke0, 1e-12)
                history.append({"step": step, "t": t, "KE": ke_cur, "IE": ie_cur, "PD": pd, "err": err})

            # Check for NaN/Inf, energy blow-up, or severe stretch collapse at the current step
            check_runtime_instability(
                step=step,
                t=t,
                ke=ke_cur,
                ie=ie_cur,
                initial_energy=ke0,
                ext_work=0.0,
                lambda_min=lam_min,
                stress_arr=self.state.get("stress"),
                domain=self.domain,
                u_vec=self.u.x.array,
                offending_cell_local=int(getattr(self.assembler, "_last_min_stretch_cell", -1)),
                comm=self.comm,
            )

        return self.u, history