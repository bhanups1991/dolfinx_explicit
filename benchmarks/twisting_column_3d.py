"""
3D Twisting Column Hyperelastic Benchmark (Lee, Gil, & Bonet, 2013; Haider et al., 2017).

Generates a structured 3D Hex8 square column (1 m x 1 m x 6 m), runs the 3D
finite-strain explicit central-difference solver coupled to vumat_nh.f, and
reports top-face twist angle theta_top(t), column height H(t), and discrete
energy conservation.

References:
  - Lee, C. H., Gil, A. J., & Bonet, J. (2013). Computers & Structures, 118, 13-38.
    DOI: https://doi.org/10.1016/j.compstruc.2012.12.008
  - Haider, J., Lee, C. H., Gil, A. J., & Bonet, J. (2017). IJNME, 109(3), 407-456.
    DOI: https://doi.org/10.1002/nme.5293

Workflow & Physics:
1. Geometry & Mesh (build_twisting_column_hex8):
     Builds a structured Hex8 box centered on [-0.5, 0.5] x [-0.5, 0.5] x [0, 6.0] m.
2. Constitutive & Kinematic Formulation (run_twisting_column):
     Models compressible Neo-Hookean rubber (rho = 1100 kg/m^3, E = 17 MPa,
     nu = 0.45 or 0.495) via vumat_nh.f with Green-Naghdi objective stress updates
     and toggleable cell-wise F-bar volumetric projection (f_bar=True/False).
3. Time Integration & Validation Target:
     Clamps the base (z = 0, u = 0) and prescribes an initial sinusoidal angular
     velocity omega_z(z, 0) = Omega_0 * sin(pi * z / (2 * H)) with Omega_0 = 105 rad/s,
     advancing to t_end = 0.1 s with stretch-adaptive central differences.
"""

from pathlib import Path
import csv
import time

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh, io
from dolfinx.fem import petsc

from materials.vumat_material import VUMATMaterialModel
from preprocessing.config import MaterialConfig
from preprocessing.fem_fields import FieldBuilder
from solvers.explicit_forces import ExplicitForceAssembler


def build_twisting_column_hex8(
    comm: MPI.Comm,
    width: float = 1.0,
    height: float = 6.0,
    n_xy: int = 6,
    n_z: int = 36,
):
    """
    Build a structured 3D Hex8 mesh of the 1 m x 1 m x 6 m twisting column.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator across which the DOLFINx mesh is partitioned.
    width : float
        Square cross-section side length W (m).
    height : float
        Column height H (m).
    n_xy : int
        Element divisions along x and y.
    n_z : int
        Element divisions along z.

    Returns
    -------
    dolfinx.mesh.Mesh
        Distributed 3D hexahedral mesh centered on x, y in [-W/2, W/2], z in [0, H].
    """
    # --- 1. Create structured Hex8 box centered on the z-axis ---
    half_w = 0.5 * width
    return mesh.create_box(
        comm,
        [[-half_w, -half_w, 0.0], [half_w, half_w, height]],
        [n_xy, n_xy, n_z],
        cell_type=mesh.CellType.hexahedron,
    )


HEX_LOCAL_FACES = (
    (0, 1, 3, 2),  # z = 0
    (0, 1, 5, 4),  # y = 0
    (0, 2, 6, 4),  # x = 0
    (1, 3, 7, 5),  # x = 1
    (2, 3, 7, 6),  # y = 1
    (4, 5, 7, 6),  # z = 1
)


def save_surface_snapshot(comm, domain, fields, u, p_cell_mpa, out_path: Path):
    """Gather deformed exterior quad faces and cell pressures (MPa) to rank 0 and save .npz."""
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)
    domain.topology.create_connectivity(tdim, fdim)
    ext_facets = set(mesh.exterior_facet_indices(domain.topology).tolist())
    c2f = domain.topology.connectivity(tdim, fdim)

    n_cells = domain.topology.index_map(tdim).size_local
    u_all = u.x.array.reshape(-1, 3)
    x_all = domain.geometry.x
    v_dofmap = fields.V.dofmap
    g_dofmap = domain.geometry.dofmap

    quads_local = []
    press_local = []
    for c in range(n_cells):
        facets = c2f.links(c)
        x_def = x_all[g_dofmap[c]] + u_all[v_dofmap.cell_dofs(c)]
        for lf, f_idx in enumerate(facets):
            if int(f_idx) in ext_facets:
                quads_local.append(x_def[list(HEX_LOCAL_FACES[lf])])
                press_local.append(p_cell_mpa[c])

    quads_local = np.array(quads_local, dtype=np.float64) if quads_local else np.zeros((0, 4, 3))
    press_local = np.array(press_local, dtype=np.float64) if press_local else np.zeros((0,))

    all_quads = comm.gather(quads_local, root=0)
    all_press = comm.gather(press_local, root=0)

    if comm.rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            quads=np.concatenate(all_quads, axis=0),
            pressure_mpa=np.concatenate(all_press, axis=0),
        )

def run_twisting_column(
    n_xy: int = 6,
    n_z: int = 36,
    nu: float = 0.45,
    omega0: float = 105.0,
    t_end: float = 0.10,
    cfl: float = 0.4,
    f_bar: bool = True,
    bulk_viscosity: bool = False,
    output_dir: Path = Path("output/twisting_column"),
):
    """
    Execute the 3D Neo-Hookean Twisting Column benchmark and export diagnostics.

    Method:
1. Constructs the 1 m x 1 m x 6 m Hex8 column and configures compressible
         Neo-Hookean material properties from Lee et al. (2013) / Haider et al. (2017):
         rho = 1100 kg/m^3, E = 17 MPa, nu = 0.45 (or 0.495 for near-incompressibility).
2. Enforces clamped base boundary conditions (u = 0 on z = 0) and initializes
         the sinusoidal angular velocity field v_0 = Omega_0 * sin(pi*z/(2*H)) * [-y, x, 0].
3. Advances the solution to t_end = 0.10 s using stretch-adaptive central differences
         with optional F-bar volumetric locking relief.

    Outputs:
      Writes `twisting_column_nu{nu}_fbar{f_bar}.csv` containing
      (t_s, theta_top_deg, H_m, KE_J, IE_J, energy_rel_err, lambda_min).
    """
    # --- 1. Build structured 3D Hex8 column mesh ---
    comm = MPI.COMM_WORLD
    width = 1.0
    height = 6.0

    domain = build_twisting_column_hex8(comm, width=width, height=height, n_xy=n_xy, n_z=n_z)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    # --- 2. Configure Neo-Hookean material (Lee et al., 2013; Haider et al., 2017) ---
    rho = 1100.0
    E = 17.0e6
    material = MaterialConfig(rho=rho, E=E, nu=nu)
    model = VUMATMaterialModel.from_neo_hookean(material, E=E, nu=nu, ndim=3)

    # --- 3. Initialize finite-strain fields and explicit force assembler ---
    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(
        domain, facet_tags, fields, model, material,
        f_bar=f_bar, bulk_viscosity=bulk_viscosity,
    )
    assembler.build_cached_forms(u)
    
    # DG0 hydrostatic pressure field p = -tr(sigma)/3 (MPa) for 3D ParaView export
    W_p = fem.functionspace(domain, ("DG", 0))
    p_dg = fem.Function(W_p, name="p_MPa")
    tag = f"nu{str(nu).replace('.', '')}_fbar{int(f_bar)}"
    xdmf_path = output_dir / f"twisting_column_{tag}.xdmf"
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    xdmf = io.XDMFFile(comm, str(xdmf_path), "w")
    xdmf.write_mesh(domain)
    xdmf.write_function(u, 0.0)
    xdmf.write_function(p_dg, 0.0)
    snap_written = False
    t_snap = 0.090  # peak twist (~345 deg)

    bs = fields.V.dofmap.index_map_bs
    n_nodes_owned = fields.V.dofmap.index_map.size_local
    n_owned = n_nodes_owned * bs
    m_owned = assembler.m_array[:n_owned]

    # --- 4. Identify clamped base DOFs (z = 0) and sinusoidal twist velocity ---
    coords = fields.V.tabulate_dof_coordinates()[:n_nodes_owned]
    tol = 1e-9
    base_nodes = np.where(np.abs(coords[:, 2]) < tol)[0]
    fixed_dofs = np.concatenate([base_nodes * bs + d for d in range(3)])
    top_corner_nodes = np.where(
        (np.abs(coords[:, 2] - height) < tol)
        & (np.abs(coords[:, 0] - 0.5 * width) < tol)
        & (np.abs(coords[:, 1] - 0.5 * width) < tol)
    )[0]

    # v_0(x, y, z) = Omega_0 * sin(pi * z / (2 * H)) * [-y, x, 0]
    omega_z = omega0 * np.sin(0.5 * np.pi * coords[:, 2] / height)
    v_owned = np.zeros((n_nodes_owned, 3), dtype=np.float64)
    v_owned[:, 0] = -omega_z * coords[:, 1]
    v_owned[:, 1] = omega_z * coords[:, 0]
    v_owned = v_owned.reshape(-1)
    v_owned[fixed_dofs] = 0.0

    # --- 5. Compute initial kinetic energy, dilatational wave speed, and base CFL step ---
    ke0 = comm.allreduce(0.5 * float(np.dot(m_owned, v_owned * v_owned)), op=MPI.SUM)

    c_d = np.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    h_min = min(width / n_xy, height / n_z)
    dt_base = cfl * h_min / c_d

    # --- 6. Allocate quadrature-point constitutive state dictionary ---
    n_cells = domain.topology.index_map(domain.topology.dim).size_local
    n_cells_global = comm.allreduce(n_cells, op=MPI.SUM)
    state = {
        "stress": np.zeros((n_cells, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.ones((n_cells, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "density": np.full((n_cells, assembler.n_qp), material.rho, dtype=np.float64),
    }

    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Twisting Column 3D | Hex8 cells: {n_cells_global} | nu={nu} | "
            f"F-bar={f_bar} | dt_0: {dt_base:.3e} s | KE_0: {ke0:.2f} J"
        )

    # --- 7. Variable-step central-difference leapfrog time-marching loop ---
    v_half = v_owned.copy()
    t = 0.0
    step = 0
    dt_prev = dt_base
    history = []
    t_wall_start = time.perf_counter()

    while t < t_end:
        lam_min = comm.allreduce(assembler.lambda_min_local, op=MPI.MIN)
        dt = min(dt_base * max(lam_min, 0.1), t_end - t)
        if dt <= 0.0:
            break

        # Kinematic displacement update with clamped base enforcement
        u.x.array[:n_owned] += dt * v_half
        u.x.array[fixed_dofs] = 0.0
        u.x.scatter_forward()

        t += dt
        step += 1

        # Constitutive VUMAT stress update and internal force assembly
        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=t, totaltime=t
        )
        
        if (not snap_written) and (t >= 0.090):
            sig = assembler.sigma_dg.x.array.reshape(-1, 3, 3)[:n_cells]
            p_mpa = -(sig[:, 0, 0] + sig[:, 1, 1] + sig[:, 2, 2]) / 3.0 * 1.0e-6
            tag = f"nu{str(nu).replace('.', '')}_fbar{int(f_bar)}"
            save_surface_snapshot(
                comm, domain, fields, u, p_mpa,
                output_dir / f"snapshot_{tag}.npz",
            )
            snap_written = True
            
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

        # --- 8. Sample twist angle, column height, and discrete energy balance ---
        if step < 10 or step % 25 == 0 or t >= t_end - 1e-15:
            ke = comm.allreduce(0.5 * float(np.dot(m_owned, v_sync * v_sync)), op=MPI.SUM)
            ie, _, _, _ = assembler.compute_internal_energy(state)
            u_nodes = u.x.array[:n_owned].reshape(-1, 3)
            cur_coords = coords + u_nodes
            H_cur = comm.allreduce(float(np.max(cur_coords[:, 2])), op=MPI.MAX)

            # Top-corner twist angle relative to initial 45 deg
            if len(top_corner_nodes) > 0:
                tc = cur_coords[top_corner_nodes[0]]
                theta_local = float(np.rad2deg(np.arctan2(tc[1], tc[0])) - 45.0)
                has_tc = 1
            else:
                theta_local = 0.0
                has_tc = 0
            theta_deg = comm.allreduce(theta_local, op=MPI.SUM) / max(comm.allreduce(has_tc, op=MPI.SUM), 1)

            rel_err = abs((ke + ie) - ke0) / ke0
            history.append((t, theta_deg, H_cur, ke, ie, rel_err, lam_min))
            if comm.rank == 0 and (step < 10 or step % 100 == 0 or t >= t_end - 1e-15):
                print(
                    f"step={step:4d} t={t*1e3:6.2f} ms | "
                    f"theta={theta_deg:7.2f} deg | H={H_cur:5.3f} m | "
                    f"KE={ke:9.2f} IE={ie:9.2f} | err={rel_err:.2e}"
                )

    xdmf.close()
    
    # --- 9. Export CSV time history ---
    t_wall = time.perf_counter() - t_wall_start
    if comm.rank == 0:
        tag = f"nu{str(nu).replace('.', '')}_fbar{int(f_bar)}"
        csv_path = output_dir / f"twisting_column_{tag}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t_s", "theta_top_deg", "H_m", "KE_J", "IE_J", "energy_rel_err", "lambda_min"])
            writer.writerows(history)
        print(f"\nCompleted {step} steps in {t_wall:.2f} s -> {csv_path}")

def run_ablation(t_end: float = 0.20, n_xy: int = 6, n_z: int = 36):
    """Run the 4-case volumetric-locking ablation: nu in {0.45, 0.495} x f_bar in {False, True}."""
    cases = [
        (0.45, False),
        (0.45, True),
        (0.495, False),
        (0.495, True),
    ]
    for nu_val, f_bar_val in cases:
        run_twisting_column(
            n_xy=n_xy,
            n_z=n_z,
            nu=nu_val,
            omega0=105.0,
            t_end=t_end,
            cfl=0.4,
            f_bar=f_bar_val,
            bulk_viscosity=False,
        )


if __name__ == "__main__":
    run_ablation(t_end=0.20)