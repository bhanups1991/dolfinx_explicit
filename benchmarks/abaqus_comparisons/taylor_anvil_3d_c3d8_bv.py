"""
3D Taylor Anvil Impact Benchmark (OFHC Copper, Johnson & Holmquist, 1988).

Generates a quarter-symmetry structured Hex8 O-grid via Gmsh, runs the 3D
finite-strain explicit central-difference solver coupled to vumat_jc.f, and
reports final rod length L_f, mushroom foot radius R_f, and discrete energy balance.

Workflow & Physics:
  1. Geometry & Mesh (build_quarter_cylinder_hex8):
     Builds a 3-patch structured O-grid (butterfly mesh) on the quarter-disk
     cross-section (R_0 = 3.8 mm) and extrudes it along +z (L_0 = 25.4 mm) into
     recombined Hex8 elements, avoiding degenerate wedge elements along the axis.
  2. Constitutive & Kinematic Formulation (run_taylor_anvil):
     Models OFHC Copper with adiabatic Johnson-Cook viscoplasticity and thermal
     softening (Johnson & Cook, 1983), Green-Naghdi objective stress updates,
     standard full-integration Hex8 kinematics without F-bar projection (f_bar=True), and linear + quadratic
     bulk viscosity (bulk_viscosity=True).
  3. Time Integration & Validation Target:
     Advances 80 us from an initial impact velocity v_z = -190 m/s against a rigid
     frictionless anvil (z = 0) using stretch-adaptive central differences, writing
     time histories to CSV and benchmarking (L_f, R_f) against Johnson & Holmquist
     (1988) experimental data (L_f = 16.20 mm, D_f = 13.50 mm, R_f = 6.75 mm).
"""

import argparse
from pathlib import Path
import csv
import time

import gmsh
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh
from dolfinx.fem import petsc

try:
    from dolfinx.io import gmsh as gmshio
except ImportError:
    from dolfinx.io import gmshio

from materials.vumat_material import VUMATMaterialModel
from preprocessing.config import MaterialConfig
from preprocessing.fem_fields import FieldBuilder
from solvers.explicit_forces import ExplicitForceAssembler


def build_quarter_cylinder_hex8(
    comm: MPI.Comm,
    radius: float = 3.8e-3,
    length: float = 25.4e-3,
    n_rad: int = 6,
    n_ax: int = 32,
):
    """
    Build a structured 3D Hex8 quarter-cylinder O-grid in Gmsh (no axis wedges).

    Method:
      1. Subdivides the quarter-circle cross-section on z = 0 into three transfinite
         quadrilateral patches: an inner square of side a = 0.45 * R adjacent to the
         symmetry axis and two outer annular-sector quads meeting at 45 deg (R/sqrt(2)).
      2. Assigns n_rad + 1 transfinite nodes along every radial and azimuthal edge
         and recombines triangles into structured bilinear quadrilaterals.
      3. Extrudes the three patches along +z over length L with n_ax structured
         layers and distributes the resulting Hex8 mesh across MPI ranks on rank 0.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator across which the DOLFINx mesh is partitioned.
    radius : float
        Initial cylinder radius R_0 (m).
    length : float
        Initial cylinder length L_0 (m).
    n_rad : int
        Number of transfinite subdivisions per O-grid patch edge (total cells = 3 * n_rad^2 * n_ax).
    n_ax : int
        Number of structured element layers along the axial (z) direction.

    Returns
    -------
    dolfinx.mesh.Mesh
        Distributed 3D hexahedral mesh of the quarter-symmetry cylinder.
    """
    # --- 1. Initialize Gmsh and construct 3-patch O-grid cross-section on z = 0 ---
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    if comm.rank == 0:
        gmsh.model.add("taylor_quarter")
        a = 0.45 * radius  # inner square half-side
        c = radius / np.sqrt(2.0)  # 45-deg point on outer arc

        # Corner and arc control points on z = 0
        p0 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0)
        p1 = gmsh.model.geo.addPoint(a, 0.0, 0.0)
        p2 = gmsh.model.geo.addPoint(a, a, 0.0)
        p3 = gmsh.model.geo.addPoint(0.0, a, 0.0)
        p4 = gmsh.model.geo.addPoint(radius, 0.0, 0.0)
        p5 = gmsh.model.geo.addPoint(c, c, 0.0)
        p6 = gmsh.model.geo.addPoint(0.0, radius, 0.0)

        # Straight edges and outer circular arcs
        l01 = gmsh.model.geo.addLine(p0, p1)
        l12 = gmsh.model.geo.addLine(p1, p2)
        l23 = gmsh.model.geo.addLine(p2, p3)
        l30 = gmsh.model.geo.addLine(p3, p0)

        l14 = gmsh.model.geo.addLine(p1, p4)
        l25 = gmsh.model.geo.addLine(p2, p5)
        l36 = gmsh.model.geo.addLine(p3, p6)

        a45 = gmsh.model.geo.addCircleArc(p4, p0, p5)
        a56 = gmsh.model.geo.addCircleArc(p5, p0, p6)

        # 3 transfinite quad patches on z = 0
        s1 = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop([l01, l12, l23, l30])])
        s2 = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop([l14, a45, -l25, -l12])])
        s3 = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop([l25, a56, -l36, -l23])])

        # --- 2. Enforce transfinite structured grid and quad recombination ---
        n_pts = n_rad + 1
        for line in (l01, l12, l23, l30, l14, l25, l36, a45, a56):
            gmsh.model.geo.mesh.setTransfiniteCurve(line, n_pts)
        for surf in (s1, s2, s3):
            gmsh.model.geo.mesh.setTransfiniteSurface(surf)
            gmsh.model.geo.mesh.setRecombine(2, surf)

        # --- 3. Extrude structured Hex8 layers along +z and generate 3D mesh ---
        extruded = gmsh.model.geo.extrude(
            [(2, s1), (2, s2), (2, s3)],
            0.0,
            0.0,
            length,
            numElements=[n_ax],
            recombine=True,
        )
        vols = [tag for dim, tag in extruded if dim == 3]
        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(3, vols, 1)
        gmsh.model.mesh.generate(3)

    # --- 4. Partition and import Gmsh model into DOLFINx across MPI ranks ---
    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, rank=0, gdim=3)
    domain = mesh_data.mesh if hasattr(mesh_data, "mesh") else mesh_data[0]

    gmsh.finalize()

    return domain


def run_taylor_anvil(
    n_rad: int = 6,
    n_ax: int = 32,
    v0: float = 190.0,
    t_end: float = 80.0e-6,
    cfl: float = 0.5,              # CFL safety factor for stretch-adaptive explicit time step
    f_bar: bool = True,
    output_dir: Path = Path("output/abaqus_comparisons"),
    history_csv_name: str = "dolfinx_taylor_adiab_c3d8_bv_history.csv",
    write_history: bool = True,
):
    """
    Execute the 3D OFHC Copper Taylor Anvil impact benchmark and export diagnostics.

    Method:
      1. Constructs the quarter-cylinder Hex8 O-grid (R_0 = 3.8 mm, L_0 = 25.4 mm) and
         configures adiabatic Johnson-Cook OFHC Copper (A = 90 MPa, B = 292 MPa,
         n = 0.31, C = 0.025, m = 1.09, cp = 383 J/(kg*K), chi = 0.9).
      2. Enforces quarter-symmetry roller boundary conditions (u_x = 0 on x = 0,
         u_y = 0 on y = 0) and a rigid frictionless anvil plane (u_z = 0 on z = 0),
         with initial downward velocity v_z = -v0 on all free nodes.
      3. Advances the solution to t_end = 80 us using a stretch-adaptive central-difference
         leapfrog scheme (dt = min(dt_base * max(lambda_min, 0.1), t_end - t)) with
         standard Hex8 kinematics (f_bar=True) and linear + quadratic bulk viscosity.

        NOTE:   The simulation time should be reported using a simulation whose results match 
                well with experiments, hence using f_bar=True, earlier tried f_bar=False thinking
                that it matches abaqus C3D8 1 to 1 becasue abaqus does not expose this as a toggle
                in the input file. However, note that C3D8 uses Abaqus's internal selective/stabilized
                volumetric treatment rather than naive full integration. 
                When looked at the result, it was as good as our experimental validation result
                with (f-bar true, hex8, bv true). Hence, just use it.
         
    Outputs & Validation Target:
      Writes `dolfinx_taylor_adiab_c3d8_bv_history.csv` containing (t, L, R_foot, KE, IE, PD,
      energy_rel_err, lambda_min) and prints final deformed geometry vs. Johnson &
      Holmquist (1988) experimental measurements (L_f = 16.20 mm, R_f = 6.75 mm).
    """
    # --- 1. Build quarter-symmetry 3D Hex8 O-grid mesh ---
    comm = MPI.COMM_WORLD
    radius = 3.8e-3
    length = 25.4e-3

    domain = build_quarter_cylinder_hex8(comm, radius=radius, length=length, n_rad=n_rad, n_ax=n_ax)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    # --- 2. Configure adiabatic OFHC Copper Johnson-Cook model (Johnson & Cook, 1983) ---
    material = MaterialConfig(rho=8960.0, E=124.0e9, nu=0.34)
    model = VUMATMaterialModel.from_johnson_cook(
                                material,
                                E=124.0e9, nu=0.34, A=90.0e6, B=292.0e6, n=0.31, C=0.025,
                                m=1.09, T_ref=293.0, T_melt=1356.0, cp=383.0, chi=0.9,
                                ndim=3,
                            )

    # --- 3. Initialize finite-strain fields and F-bar + bulk-viscosity force assembler ---
    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(domain, facet_tags, fields, model, material, f_bar=f_bar, bulk_viscosity=True)
    assembler.build_cached_forms(u)

    bs = fields.V.dofmap.index_map_bs
    n_nodes_owned = fields.V.dofmap.index_map.size_local
    n_owned = n_nodes_owned * bs
    m_owned = assembler.m_array[:n_owned]

    # --- 4. Identify symmetry/anvil boundary DOFs and initial impact velocity field ---
    # Boundary DOFs (owned): x=0 -> ux=0, y=0 -> uy=0, z=0 -> uz=0
    coords = fields.V.tabulate_dof_coordinates()[:n_nodes_owned]
    tol = 1e-9
    fixed_x = np.where(np.abs(coords[:, 0]) < tol)[0] * bs + 0
    fixed_y = np.where(np.abs(coords[:, 1]) < tol)[0] * bs + 1
    fixed_z = np.where(np.abs(coords[:, 2]) < tol)[0] * bs + 2
    anvil_nodes = np.where(np.abs(coords[:, 2]) < tol)[0]
    fixed_dofs = np.unique(np.concatenate([fixed_x, fixed_y, fixed_z]))

    # Initial velocity v_z = -v0 everywhere except z = 0 anvil nodes
    v_owned = np.zeros((n_nodes_owned, 3), dtype=np.float64)
    v_owned[:, 2] = -v0
    v_owned = v_owned.reshape(-1)
    v_owned[fixed_dofs] = 0.0

    # --- 5. Compute initial kinetic energy, dilatational wave speed, and base CFL step ---
    ke0 = comm.allreduce(0.5 * float(np.dot(m_owned, v_owned * v_owned)), op=MPI.SUM)

    E, nu, rho = material.E, material.nu, material.rho
    c_d = np.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    h_min_local = float(np.min([length / n_ax, (0.45 * radius) / n_rad]))
    h_min = comm.allreduce(h_min_local, op=MPI.MIN)
    dt_base = cfl * h_min / c_d

    # --- 6. Allocate quadrature-point constitutive state dictionary ---
    n_cells = domain.topology.index_map(domain.topology.dim).size_local
    n_cells_global = comm.allreduce(n_cells, op=MPI.SUM)
    state = {
        "stress": np.zeros((n_cells, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((n_cells, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "density": np.full((n_cells, assembler.n_qp), material.rho, dtype=np.float64),
    }

    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Taylor Anvil 3D | Hex8 cells: {n_cells_global} | dt_0: {dt_base:.3e} s | KE_0: {ke0:.4f} J")

    # --- 7. Variable-step central-difference leapfrog time-marching loop ---
    v_half = v_owned.copy()
    t = 0.0
    step = 0
    dt_prev = dt_base
    history = []
    t_wall_start = time.perf_counter()

    while t < t_end:
        # Adapt time step to current minimum principal stretch lambda_min
        lam_min = comm.allreduce(assembler.lambda_min_local, op=MPI.MIN)
        dt = min(dt_base * max(lam_min, 0.1), t_end - t)
        if dt <= 0.0:
            break

        # Kinematic displacement update with Dirichlet symmetry/anvil enforcement
        u.x.array[:n_owned] += dt * v_half
        u.x.array[fixed_dofs] = 0.0
        u.x.scatter_forward()

        t += dt
        step += 1

        # Constitutive VUMAT stress update and internal force assembly
        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=t, totaltime=t
        )

        with assembler.f_int.localForm() as loc:
            loc.set(0.0)
        petsc.assemble_vector(assembler.f_int, assembler.internal_form)
        assembler.f_int.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
        )

        # Lumped-mass nodal accelerations and midpoint leapfrog velocity update
        a_owned = -assembler.f_int.array[:n_owned] / m_owned
        a_owned[fixed_dofs] = 0.0

        dt_mid = 0.5 * (dt_prev + dt)
        v_sync = v_half + 0.5 * dt * a_owned
        v_half = v_half + dt_mid * a_owned
        v_half[fixed_dofs] = 0.0
        dt_prev = dt

        # --- 8. Sample geometry, energies, and conservation diagnostics ---
        if step < 10 or step % 25 == 0 or t >= t_end - 1e-15:
            ke = comm.allreduce(0.5 * float(np.dot(m_owned, v_sync * v_sync)), op=MPI.SUM)
            ie, pd, _, _ = assembler.compute_internal_energy(state)
            u_nodes = u.x.array[:n_owned].reshape(-1, 3)
            cur_coords = coords + u_nodes
            L_cur = comm.allreduce(float(np.max(cur_coords[:, 2])), op=MPI.MAX)
            if len(anvil_nodes) > 0:
                r_local = float(np.max(np.hypot(cur_coords[anvil_nodes, 0], cur_coords[anvil_nodes, 1])))
            else:
                r_local = 0.0
            R_cur = comm.allreduce(r_local, op=MPI.MAX)
            rel_err = abs((ke + ie) - ke0) / ke0
            history.append((t, L_cur, R_cur, ke, ie, pd, rel_err, lam_min))
            if comm.rank == 0 and ((step < 10) or (step % 100 == 0 or t >= t_end - 1e-15)):         # Log initial startup steps and every 100th step thereafter
                print(
                    f"step={step:4d} t={t*1e6:6.2f} us | "
                    f"L={L_cur*1e3:6.3f} mm | R_f={R_cur*1e3:6.3f} mm | "
                    f"KE={ke:6.3f} IE={ie:6.3f} PD={pd:6.3f} | err={rel_err:.2e}"
                )

    # --- 9. Export CSV time history and compare final dimensions with experiment ---
    t_wall = time.perf_counter() - t_wall_start
    if comm.rank == 0:
        if write_history:
            csv_path = output_dir / history_csv_name
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["t_s", "L_m", "R_foot_m", "KE_J", "IE_J", "PD_J", "energy_rel_err", "lambda_min"])
                writer.writerows(history)
        L_f, R_f = history[-1][1] * 1e3, history[-1][2] * 1e3
        print(f"\nCompleted {step} steps in {t_wall:.2f} s.")
        print(f"Computed:     L_f = {L_f:.2f} mm, D_f = {2*R_f:.2f} mm (R_f = {R_f:.2f} mm)")
        print("Experimental: L_f = 16.20 mm, D_f = 13.50 mm (R_f = 6.75 mm) [Johnson & Holmquist 1988]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3D Taylor Anvil benchmark in dolfinx_explicit.")
    parser.add_argument("--n-rad", type=int, default=6, help="Number of radial O-grid subdivisions")
    parser.add_argument("--n-ax", type=int, default=32, help="Number of axial element layers")
    parser.add_argument("--v0", type=float, default=190.0, help="Initial impact velocity (m/s)")
    parser.add_argument("--t-end", type=float, default=80.0e-6, help="Simulation end time (s)")
    parser.add_argument("--cfl", type=float, default=0.5, help="CFL safety factor")
    parser.add_argument("--f-bar", dest="f_bar", action="store_true", default=True, help="Enable F-bar volumetric projection")
    parser.add_argument("--no-f-bar", dest="f_bar", action="store_false", help="Disable F-bar volumetric projection")
    parser.add_argument("--outdir", type=Path, default=Path("output/abaqus_comparisons"), help="Output directory")
    parser.add_argument("--history-name", type=str, default="dolfinx_taylor_adiab_c3d8_bv_history.csv", help="History CSV filename")
    parser.add_argument("--no-history", action="store_true", help="Skip writing history CSV (for timing sweeps)")
    args = parser.parse_args()

    run_taylor_anvil(
        n_rad=args.n_rad,
        n_ax=args.n_ax,
        v0=args.v0,
        t_end=args.t_end,
        cfl=args.cfl,
        f_bar=args.f_bar,
        output_dir=args.outdir,
        history_csv_name=args.history_name,
        write_history=not args.no_history,
    )


if __name__ == "__main__":
    main()
