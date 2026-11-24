# ---
# block 7: explicit time integration
# ---
import os
import ufl
import numpy as np
from mpi4py import MPI
from dolfinx import fem
from dolfinx.io import VTKFile
import cProfile
import pstats
import csv

from preprocessing.save_metadata import save_simulation_metadata
from preprocessing.constants import * # import time comes from here
from preprocessing.mesh import MeshBuilder
from preprocessing.fem_fields import FieldBuilder
from preprocessing.pulses import LoadPulse
from preprocessing.boundary_conditions import BoundaryConditionBuilder
from preprocessing.config import (
                                    GeometryConfig,
                                    MaterialConfig,
                                    TimeConfig,
                                    LoadConfig,
                                    OutputConfig,
                                    SolverConfig
                                  )
from materials.von_mises_bilinear import BilinearVonMisesModel
from materials.df_small_strain import SmallStrainDFModel
from solvers.explicit_forces import ExplicitForceAssembler
from postprocessing.recorder import TimeHistoryRecorder
from postprocessing.save_field_data import FieldDataSaver
from postprocessing.plot_distal_end_history import Foam2DPlotter
from postprocessing.generate_xt_plots import XTPlotter
from postprocessing.front_tracking import FrontTracker

def compute_energy_residual_percent(
                                        residual,
                                        external_work,
                                        total_energy,
                                        energy_floor=1.0e-16,
                                    ):
    energy_scale = max(
                            abs(external_work),
                            abs(total_energy),
                            energy_floor,
                        )
    return 100.0 * residual / energy_scale


class FoamPlaneStrainSimulationExplicit:
    """
    Explicit dynamic simulation of a 2D plane-strain foam bar.
    Uses central-difference time integration:
        v^{n+1/2} = v^{n-1/2} + (dt / m) * f^n
        u^{n+1}   = u^n + dt * v^{n+1/2}
    where f^n = f_ext^n - f_int^n, and m is lumped mass per DOF.
    """

    def __init__(self, geometry: GeometryConfig, material: MaterialConfig, time_cfg: TimeConfig, load_cfg: LoadConfig, output_cfg: OutputConfig, solver_cfg: SolverConfig):
        self.geometry = geometry
        self.material = material
        self.time_cfg = time_cfg
        self.load_cfg = load_cfg
        self.output_cfg = output_cfg
        self.solver_cfg = solver_cfg
        self.fields = FieldBuilder

        self.domain = None
        self.facet_tags = None
        self.V = None
        self.u = None
        self.v_half = None   # velocity at half time step
        self.field_builder = None
        self.material_model = None
        self.load_pulse = None
        self.bc_builder = None
        self.force_assembler = None
        self._save_field_data = None
        self.recorder = TimeHistoryRecorder()
        self.output_dir = self.output_cfg.output_dir
        
        # minimum principal stretch across locally owned quadrature points
        self.lambda_min_local = 1.0

    def setup(self):
        """Initialize mesh, fields, material, loading, and force assembler."""

        self.domain, self.facet_tags    = MeshBuilder(self.geometry).build()
        self.dim_                       = self.domain.geometry.dim
        self.field_builder              = FieldBuilder(self.domain, element_degree=1, finite_strain=self.solver_cfg.finite_strain)
        self.V, self.u, self.v_test, \
            self.du                     = self.field_builder.build()

        # For now, use the bilinear von Mises placeholder or pure elastic model
        # self.material_model             = BilinearVonMisesModel(self.material)
        self.material_model             = SmallStrainDFModel(self.material)
        self.load_pulse                 = LoadPulse(self.load_cfg)
        self.bc_builder                 = BoundaryConditionBuilder(self.domain, self.facet_tags, self.load_pulse)

        # Force assembler (explicit)
        self.force_assembler = ExplicitForceAssembler(
            self.domain, self.facet_tags, self.field_builder, self.material_model, self.material
        )

        self.force_assembler.build_cached_forms(self.u)
        
        
        # ------------------------------------------------------------------
        # Constitutive state: owned and managed by the simulation
        # ------------------------------------------------------------------

        self.num_local_cells = (
                                    self.domain.topology.index_map(
                                        self.domain.topology.dim
                                    ).size_local
                                )

        n_cells = self.num_local_cells

        # self.constitutive_state = {
        #                                 "stress": np.zeros((n_cells, 6), dtype=np.float64),
        #                                 "statev": np.zeros((n_cells, self.material_model.nstatev), dtype=np.float64),
        #                                 "enerintern": np.zeros(n_cells, dtype=np.float64),
        #                                 "enerinelas": np.zeros(n_cells, dtype=np.float64),
        #                                 "density": np.full(n_cells, self.material.rho, dtype=np.float64),
        #                             }
        
        self.constitutive_state = {
                                        "stress": np.zeros((n_cells, 4, 6)),
                                        "statev": np.zeros((n_cells, 4, self.material_model.nstatev)),
                                        "enerintern": np.zeros((n_cells, 4)),
                                        "enerinelas": np.zeros((n_cells, 4)),
                                        "density": np.full((n_cells, 4), self.material.rho),
                                    }

        
        # Lumped mass vector
        self.M_array                    = self.force_assembler.assemble_mass_lumped()

        # Velocity at half-step
        self.v_half = fem.Function(self.V, name="v_half")
        self.v_half.x.array[:] = 0.0

        # Initial displacement
        self.u.x.array[:] = 0.0

        # Postprocessor (NOTE: this is a birectional bridge; both classes share information from their self/init blocks)
        # --- FLOW OF INFORMATION ---
        # When instantiated (e.g., self._save_field_data = FieldDataSaver(self)),
        # the simulation GIVES a reference of itself (self) to the FieldDataSaver.
        # This grants the saver direct access to all simulation states (domain, fields, material).
        # The resulting FieldDataSaver object is stored here as self._save_field_data, 
        # creating a tightly-coupled helper relationship where the saver pulls live data 
        # from the simulation when writing outputs.
        self._save_field_data = FieldDataSaver(self)

        if self.output_cfg.save_fields:

            self.field_output_dir = os.path.join(self.output_dir, "field_data")
            os.makedirs(self.field_output_dir, exist_ok=True)
            vtk_path = os.path.join(self.field_output_dir, "field_data_u_eps_sigma.pvd",)
            self.vtk_file = VTKFile(MPI.COMM_WORLD, vtk_path, "w")
            self.vtk_file.write_mesh(mesh=self.domain, t=0.0)
    
    
    def run(self):
        """
        Explicit central-difference / leapfrog time stepping.

        Stored states:
        - self.u      : displacement at full time level u^n
        - self.v_half : velocity at half time level v^{n+1/2}

        Update pattern:
        1. Enforce displacement BCs on u^n before force assembly.
        2. Assemble f_int(u^n) and f_ext(t_n), then compute a^n.
        3. Update v^{n+1/2} from v^{n-1/2}.
        4. Update u^{n+1} from u^n using v^{n+1/2}.
        5. Enforce displacement BCs at t_{n+1} on updated u^{n+1}.
        6. Compute diagnostics on the updated configuration.

        Notes:
        - KE printed below is based on the half-step velocity v^{n+1/2}.
        - IE is computed from the updated displacement u^{n+1}.
        - External work is accumulated with a trapezoidal force rule:
        dW_ext ≈ 0.5 * (f_ext^n + f_ext^{n+1}) · (u^{n+1} - u^n)
        - For fixed Dirichlet DOFs, v_half is zeroed after update.
        NOTE: If later use nonzero prescribed displacement/velocity BCs,
        this part should be generalized.
        """
        
        self.setup()

        # --------------------------------------------------
        # Automatic explicit time-step calculation
        # --------------------------------------------------

        dt_critical, elastic_wave_speed, h_min = self.compute_stable_time_step()
        self.elastic_wave_speed = elastic_wave_speed

        # Apply user-defined maximum time increment
        dt_candidate = min(
                            self.time_cfg.dt_maximum,
                            dt_critical,
                        )

        # Use a constant time increment and reach t_end exactly
        nsteps = int(np.ceil(self.time_cfg.t_end / dt_candidate))

        dt = self.time_cfg.t_end / nsteps

        # Store time-step diagnostics
        self.dt_cfl = h_min / elastic_wave_speed
        self.dt_critical = dt_critical
        self.dt_used = dt
        self.nsteps = nsteps
        self.elastic_wave_speed = elastic_wave_speed
        self.h_min = h_min

        # initialize xt plotter after elastic_wave_speed is computed
        self.xt_plotter = XTPlotter(self)
        

        # --------------------------------------------------
        # save simulation metadata for later reference
        # --------------------------------------------------

        if MPI.COMM_WORLD.rank == 0:

            runtime_metadata = {
                                    "dt_cfl": self.dt_cfl,
                                    "dt_critical": self.dt_critical,
                                    "dt_used": self.dt_used,
                                    "nsteps": self.nsteps,
                                    "elastic_wave_speed": self.elastic_wave_speed,
                                    "minimum_element_dimension": self.h_min,
                                    "characteristic_length": self.geometry.length,
                                    "characteristic_time": self.geometry.length / self.elastic_wave_speed,
                                }

            metadata_path = save_simulation_metadata(self, runtime=runtime_metadata)

            print(f"Saved simulation metadata to {metadata_path}")

            print("\nEXPLICIT TIME-STEP INFORMATION")
            print("-" * 55)
            print(f"Elastic wave speed       : {elastic_wave_speed:.6e} m/s")
            print(f"Minimum element dimension: {h_min:.6e} m")
            print(f"CFL time increment       : {self.dt_cfl:.6e} s")
            print(f"Critical time increment  : {dt_critical:.6e} s")
            print(f"Maximum permitted dt     : {self.time_cfg.dt_maximum:.6e} s")
            print(f"Selected time increment  : {dt:.6e} s")
            print(f"Number of time steps     : {nsteps}")
            print("-" * 55)


        M_array = self.M_array
        
        # Number of locally owned displacement DOFs (excluding ghosts)
        bs = self.V.dofmap.index_map_bs
        n_owned_dofs = self.V.dofmap.index_map.size_local * bs

        
        if not np.all(np.isfinite(M_array)):
            raise RuntimeError("Non-finite entries in lumped mass vector.")

        if np.any(M_array <= 0.0):
            raise RuntimeError("Non-positive entries in lumped mass vector.")
        
        local_mass = np.sum(M_array[:n_owned_dofs])
        global_mass = MPI.COMM_WORLD.allreduce(local_mass, op=MPI.SUM)

        if MPI.COMM_WORLD.rank == 0:
            print(f"Global lumped mass: {global_mass:.12e}")
        
        if M_array.size != n_owned_dofs:
            raise RuntimeError(
                f"Mass vector size mismatch: {M_array.size} != {n_owned_dofs}"
            )
        
        
        start_time = time.perf_counter()
        
        
        # Energy history CSV (written only by MPI rank 0)
        self.energy_csv_file = None
        self.energy_csv_writer = None

        if MPI.COMM_WORLD.rank == 0:
            os.makedirs(self.output_dir, exist_ok=True)

            energy_csv_path = os.path.join(
                self.output_dir, "energy_data.csv"
            )

            self.energy_csv_file = open(
                energy_csv_path, "w", newline=""
            )

            self.energy_csv_writer = csv.writer(self.energy_csv_file)

            self.energy_csv_writer.writerow([
                "step", "t", "elapsed_s",
                "KE", "IE", "E_inelas", "TE",
                "W_ext", "res", "res_pct"
            ])

        comm = MPI.COMM_WORLD
        
        if comm.rank == 0:
            print(f"Running explicit simulation on {comm.size} MPI rank(s).")
            
            
        # ---------------------------------
        # Initial state at t = 0
        # ---------------------------------
        t0 = 0.0

        # Enforce initial displacement BCs on u^0 before assembling initial forces
        bcs_0, traction_0 = self.bc_builder.build(self.V, t0)
        for bc in bcs_0:
            bc.set(self.u.x.array)

        # Initial forces and leapfrog bootstrap:
        # v^{-1/2} = v^0 - 0.5*dt*a^0, with v^0 = 0
        f_int_0 = self.force_assembler.assemble_internal_force()
        f_ext_0 = self.force_assembler.assemble_external_force(traction_0)
        a0_array = (f_ext_0.array - f_int_0.array) / M_array

        self.v_half.x.array[:n_owned_dofs] = -0.5 * dt * a0_array
        self.v_half.x.scatter_forward()

        # For homogeneous fixed displacement DOFs (u=0 at endwall), keep half-step velocity zero there
        for bc in bcs_0:
            bc.set(self.v_half.x.array)

        # Initialize diagnostics printouts
        external_work = 0.0

        # Physical initial velocity is zero.
        ke = 0.0
        
        save_step = (0 % self.time_cfg.save_every == 0)           # if True, sigma and eps projection will also be computed.
        ie, e_inelas, self.sigma_projection, self.eps_projection = (
                                                            self.force_assembler.compute_internal_energy(
                                                                self.constitutive_state,
                                                                self.u.x.array[:] * 0.0,
                                                                project_fields=save_step,
                                                            )
                                                        )
        te = ke + ie
        energy_residual = external_work - te

        energy_residual_pct = compute_energy_residual_percent(
                                                            energy_residual,
                                                            external_work,
                                                            te,
                                                        )

        if comm.rank == 0:
            print(
                f"{'step':>12} {'t':>15} {'elapsed':>12} "
                f"{'KE':>12} {'IE':>12} {'TE=KE+IE':>14} "
                f"{'W_ext':>14} {'res=Wext-TE':>14} {'res_%energy_scale':>12}"                  # \[r_{\%}=100\frac{W_{\mathrm{ext}}-(K+U)}{\max(|W_{\mathrm{ext}}|,\ |K+U|,\ E_{\mathrm{floor}})}.\]
            )
            print("-" * 136)
            elapsed = time.perf_counter() - start_time
            print(
                f"{0:12d} {t0:15.4e} {elapsed:12.2f} s "
                f"{ke: .6e} {ie: .6e} {te: .6e} "
                f"{external_work: .6e} {energy_residual: .6e} {energy_residual_pct: .4e}"
            )
            
            self.energy_csv_writer.writerow([
                0, t0, elapsed,
                ke, ie, e_inelas, te,
                external_work, energy_residual,
                energy_residual_pct
            ])

            self.energy_csv_file.flush()

        # Save initial outputs if requested at step 0 (saved always, 0 % number is always 0 in python, so condition is always satisfied)
        if 0 % self.time_cfg.save_every == 0:
            self._save_field_data._average_distal_sigma_xx(t0, self.sigma_projection)
            self._save_field_data._eps_sigma_xx_midline(t0, self.eps_projection, self.sigma_projection)
            self._save_field_data._record_vumat_midline_state(t0)

        if self.output_cfg.save_fields:
            self.u.name = "displacement"
            self.eps_projection.name = "strain"
            self.sigma_projection.name = "stress"
            
            # Write CG1 (displacement) and DG0 (stress/strain) separately to avoid reader errors
            # self.vtk_file.write_function([self.u], t)
            self.vtk_file.write_function([self.u, self.eps_projection, self.sigma_projection], t0)

        self.profiler = None
        if comm.rank == 0:
            self.profiler = cProfile.Profile()
            self.profiler.enable()
            
        # ---
        # main leapfrog time-integration loop (belytschko et al 2014 ch 6)
        # ---
        t_n = 0.0
        dt_prev = dt
        step = 0
        t_end = self.time_cfg.t_end

        while t_n < t_end - 1.0e-15 * max(1.0, t_end):
            step += 1

            # dynamic cfl time-step scaling from minimum principal stretch (belytschko et al 2014 sec 6.3, holzapfel 2000 ch 2)
            if self.solver_cfg.finite_strain:
                lambda_min_global = comm.allreduce(
                    self.force_assembler.lambda_min_local,
                    op=MPI.MIN,
                )
                if lambda_min_global <= 0.0:
                    raise RuntimeError(
                        f"Element inversion detected: lambda_min = {lambda_min_global:.4e}"
                    )
                dt_next = min(dt, self.dt_critical * lambda_min_global, t_end - t_n)
            else:
                dt_next = min(dt, t_end - t_n)

            # average step for variable-step central-difference velocity update (belytschko et al 2014 sec 6.2.1)
            dt_vel = 0.5 * (dt_prev + dt_next)
            t_np1 = t_n + dt_next

            # save u^n for external work increment
            u_n_array = self.u.x.array.copy()

            # build and enforce bcs at t_n on current displacement u^n
            bcs_n, traction_n = self.bc_builder.build(self.V, t_n)
            for bc in bcs_n:
                bc.set(self.u.x.array)

            # assemble internal force and scale cached unit external force
            f_int_n = self.force_assembler.assemble_internal_force()
            f_int_owned = f_int_n.array[:n_owned_dofs]
            f_ext_n_owned = self.force_assembler.get_external_force_owned(traction_n)

            if not np.all(np.isfinite(f_int_owned)):
                raise RuntimeError("Non-finite internal force.")

            if not np.all(np.isfinite(f_ext_n_owned)):
                raise RuntimeError("Non-finite external force.")

            # nodal acceleration from lumped-mass momentum balance (hughes 2000 ch 9)
            a_n_array = (f_ext_n_owned - f_int_owned) / M_array

            # store previous half-step velocity
            v_half_old = self.v_half.x.array.copy()

            # variable-step leapfrog velocity update (belytschko et al 2014 sec 6.2.1)
            self.v_half.x.array[:n_owned_dofs] += dt_vel * a_n_array
            self.v_half.x.scatter_forward()

            # enforce zero velocity at constrained dofs
            for bc in bcs_n:
                bc.set(self.v_half.x.array)

            # reconstruct integer-time velocity at t_n via linear interpolation (belytschko et al 2014 sec 6.2.1)
            v_integer = (
                dt_next * v_half_old + dt_prev * self.v_half.x.array
            ) / (dt_prev + dt_next)

            # energy diagnostics at integer time t_n (belytschko et al 2014 sec 6.2.2)
            if step > 1 and (step - 1) % self.time_cfg.save_every == 0:

                # kinetic energy using integer-time velocity
                ke_local = 0.5 * np.sum(self.M_array * v_integer[:n_owned_dofs] ** 2)
                ke = comm.allreduce(ke_local, op=MPI.SUM)

                # internal energy from constitutive state at t_n
                ie, e_inelas, _, _ = self.force_assembler.compute_internal_energy(
                    self.constitutive_state,
                    project_fields=False,
                )

                te = ke + ie

                energy_residual = external_work - te

                energy_residual_pct = compute_energy_residual_percent(
                    energy_residual,
                    external_work,
                    te,
                )

                if comm.rank == 0:
                    elapsed = time.perf_counter() - start_time

                    print(
                        f"{step-1:12d} {t_n:15.4e} {elapsed:12.2f} s "
                        f"{ke: .6e} {ie: .6e} {te: .6e} "
                        f"{external_work: .6e} "
                        f"{energy_residual: .6e} "
                        f"{energy_residual_pct: .4e}"
                    )

                    self.energy_csv_writer.writerow([
                        step - 1, t_n, elapsed,
                        ke, ie, e_inelas, te,
                        external_work,
                        energy_residual,
                        energy_residual_pct,
                    ])

                    self.energy_csv_file.flush()

            # enforce homogeneous fixed displacement dofs on half-step velocity
            for bc in bcs_n:
                bc.set(self.v_half.x.array)

            # displacement update u^{n+1} = u^n + dt^{n+1/2} * v^{n+1/2} (belytschko et al 2014 sec 6.2.1)
            self.u.x.array[:n_owned_dofs] += dt_next * self.v_half.x.array[:n_owned_dofs]
            self.u.x.scatter_forward()

            # enforce displacement bcs at updated time level t_{n+1}
            bcs_np1, traction_np1 = self.bc_builder.build(self.V, t_np1)
            for bc in bcs_np1:
                bc.set(self.u.x.array)

            # re-enforce zero half-step velocity on fixed dofs after displacement correction
            for bc in bcs_np1:
                bc.set(self.v_half.x.array)

            # displacement increment and constitutive stress update via vumat (hughes & winget 1980)
            du_array = self.u.x.array - u_n_array

            self.force_assembler.du.x.array[:] = du_array
            self.force_assembler.du.x.scatter_forward()
            self.force_assembler.update_stress_with_vumat(
                dt_next,
                constitutive_state=self.constitutive_state,
                steptime=t_n,
                totaltime=t_n,
            )

            # trapezoidal external work increment over step (belytschko et al 2014 sec 6.2.2)
            f_ext_np1_owned = self.force_assembler.get_external_force_owned(traction_np1)

            local_dW_ext = 0.5 * np.dot(
                f_ext_n_owned + f_ext_np1_owned,
                du_array[:n_owned_dofs],
            )
            dW_ext = comm.allreduce(local_dW_ext, op=MPI.SUM)
            external_work += dW_ext

            save_step = (step % self.time_cfg.save_every == 0)

            if save_step:
                ie, e_inelas, self.sigma_projection, self.eps_projection = (
                    self.force_assembler.compute_internal_energy(
                        self.constitutive_state,
                        du_array=None,
                        project_fields=True,
                    )
                )
                self._save_field_data._average_distal_sigma_xx(t_np1, self.sigma_projection)
                self._save_field_data._eps_sigma_xx_midline(t_np1, self.eps_projection, self.sigma_projection)
                self._save_field_data._record_vumat_midline_state(t_np1)

            if self.output_cfg.save_fields & save_step:
                self.u.name = "displacement"
                self.eps_projection.name = "strain"
                self.sigma_projection.name = "stress"
                self.vtk_file.write_function([self.u, self.eps_projection, self.sigma_projection], t_np1)

            # advance time trackers for next explicit step
            t_n = t_np1
            dt_prev = dt_next

        self.finalize()


    def finalize(self):
        comm = MPI.COMM_WORLD

        if self.energy_csv_file is not None:
            self.energy_csv_file.close()
            self.energy_csv_file = None

        # Serial CSV export, front tracking, and x-t plotting (rank 0 only)
        if self.output_cfg.save_csv and comm.rank == 0:
            os.makedirs(self.output_dir, exist_ok=True)

            # Save distal-end stress history.
            df = self.recorder.scalars_to_dataframe()
            csv_path = os.path.join(self.output_dir, self.solver_cfg.distal_stress_filename)
            df.to_csv(csv_path, index=False)
            print(f"Saved distal-end stress history to {csv_path}")

            # Save mid-axis stress history for x-t plots.
            df = self.recorder.vectors_to_dataframe("sigma_xx_midaxis")
            csv_path = os.path.join(self.output_dir, self.solver_cfg.midaxis_stress_filename)
            df.to_csv(csv_path, index=False)
            print(f"Saved mid-axis stress history to {csv_path}")

            # Save VUMAT state-variable histories.
            state_histories = {
                "eq_plas_midaxis": "midaxis_eq_plas.csv",
                "yield_stress_midaxis": "midaxis_yield_stress.csv",
                "sigma_hat_midaxis": "midaxis_sigma_hat.csv",
            }
            for name, filename in state_histories.items():
                df = self.recorder.vectors_to_dataframe(name)
                if not df.empty:
                    csv_path = os.path.join(self.output_dir, filename)
                    df.to_csv(csv_path, index=False)
                    print(f"Saved {name} history to {csv_path}")

            # Track plastic-wave front using accumulated equivalent plastic strain (SDV4).
            try:
                self.front_tracker_plas = FrontTracker(
                    self, front_method="eq_plas", plastic_strain_tol=1e-10,
                    output_dir=os.path.join(self.output_dir, "front_tracking", "eq_plas"),
                )
                self.front_tracker_plas.track()
            except RuntimeError as exc:
                print(f"Skipping eq_plas front tracking: {exc}")

            # Track plastic-wave front using the stress ratio (SDV24 / SDV1).
            try:
                self.front_tracker_ratio = FrontTracker(
                    self, front_method="stress_ratio", stress_ratio_threshold=1.0,
                    output_dir=os.path.join(self.output_dir, "front_tracking", "stress_ratio"),
                )
                self.front_tracker_ratio.track()
            except RuntimeError as exc:
                print(f"Skipping stress_ratio front tracking: {exc}")

            # Save and plot stress x-t field if enabled.
            if self.output_cfg.plot_xt:
                self.xt_plotter.save_xt_data()
                self.xt_plotter.plot_xt()

        # Collective close for VTKFile (must be called on all ranks)
        if hasattr(self, "vtk_file") and self.vtk_file:
            self.vtk_file.close()
            if comm.rank == 0:
                print("Closed VTK field output file successfully.")

        if self.profiler is not None:
            self.profiler.disable()
            stats = pstats.Stats(self.profiler).sort_stats("cumtime")
            stats.print_stats(20)

            
            # --------------------------------------------------------------
            # Save distal-end transmitted normal force history.
            # --------------------------------------------------------------
            if MPI.COMM_WORLD.rank == 0:

                df_distal = self.recorder.scalars_to_dataframe()

                force_columns = [
                    "time",
                    "mean_normal_traction_distal",
                    "transmitted_normal_force_distal_per_unit_thickness",
                ]

                force_df = df_distal[force_columns]

                force_path = os.path.join(
                    self.output_dir,
                    "distal_endwall_force.csv",
                )

                force_df.to_csv(
                    force_path,
                    index=False,
                )

                print(
                    f"Saved distal-end transmitted force history to {force_path}"
                )

        # Collective close for VTKFile (must be called on all ranks)
        if hasattr(self, "vtk_file") and self.vtk_file:
            self.vtk_file.close()
            if comm.rank == 0:
                print("Closed VTK field output file successfully.")

        # Disable and print profiler on rank 0 only
        if self.profiler is not None:
            self.profiler.disable()
            stats = pstats.Stats(self.profiler).sort_stats("cumtime")
            stats.print_stats(20)    
        
    def compute_kinetic_energy(self):
        """
        K = 1/2 * sum_i m_i * v_i^2
        """
        return 0.5 * np.sum(self.M_array * self.v_half.x.array**2)
    
    
    def compute_stable_time_step(self):
        """
        Estimate the explicit stability limit using the elastic
        dilatational-wave speed and the minimum mesh dimension.

        Returns
        -------
        dt_critical : float
            Conservative critical time-step estimate [s].
        elastic_wave_speed: float
            Elastic dilatational-wave speed [m/s].
        h_min : float
            Minimum element dimension [m].
        """

        # VUMAT elastic properties
        E = self.material.elas_mod
        nu = self.material.elas_pr
        rho = self.material.rho

        if E <= 0.0 or rho <= 0.0:
            raise ValueError("Elastic modulus and density must be positive.")

        if not (-1.0 < nu < 0.5):
            raise ValueError("Invalid Poisson's ratio for isotropic elasticity.")

        # Isotropic elastic constants
        mu = E / (2.0 * (1.0 + nu))

        lam = (
            nu * E
            / ((1.0 + nu) * (1.0 - 2.0 * nu))
        )

        # Dilatational-wave speed
        elastic_wave_speed = np.sqrt((lam + 2.0 * mu) / rho)

        # Structured rectangular reference mesh
        dx = self.geometry.length / self.geometry.nx
        dy = self.geometry.height / self.geometry.ny

        h_min = min(dx, dy)

        # Conservative CFL estimate
        safety_factor = 0.8

        dt_cfl = h_min / elastic_wave_speed
        dt_critical = safety_factor * dt_cfl

        return dt_critical, elastic_wave_speed, h_min