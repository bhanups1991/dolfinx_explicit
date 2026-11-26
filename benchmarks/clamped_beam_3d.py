"""
3D Impulsively Loaded Clamped Beam Benchmark (Menkes & Opat, 1973; Jones, 2012).

Generates a quarter-symmetry structured 3D Hex8 mesh of a fully clamped Al 6061-T6
beam (span 2L = 200 mm, width b = 25.4 mm, thickness H = 6.35 mm), runs the 3D
finite-strain explicit central-difference solver coupled to vumat_jc.f, and
reports midpoint deflection w_mid(t), permanent set W_f / H, and discrete energy balance.

References:
  - Menkes, S. B., & Opat, H. J. (1973). Broken beams. Experimental Mechanics,
    13(11), 480-486. DOI: https://doi.org/10.1007/BF02322734
  - Jones, N. (2012). Structural Impact (2nd ed., Ch. 7). Cambridge University Press.
    DOI: https://doi.org/10.1017/CBO9780511820625
  - Lesuer, D. R., Kay, G. J., & LeBlanc, M. M. (2001). Modeling large-strain,
    high-rate deformation in metals. LLNL Report UCRL-JC-134118 (Al 6061-T6 JC constants).

Workflow & Physics:
1. Geometry & Mesh (build_quarter_beam_hex8):
     Exploits double symmetry on x in [0, L] (midspan at x = 0, clamped end at x = L),
     y in [0, b/2] (width symmetry at y = 0), and z in [-H/2, H/2] (through-thickness).
2. Constitutive & Kinematic Formulation (run_clamped_beam):
     Models Al 6061-T6 with adiabatic Johnson-Cook plasticity (A = 324 MPa,
     B = 114 MPa, n = 0.42, C = 0.002, m = 1.34, cp = 896 J/(kg*K), chi = 0.9),
     Green-Naghdi objective stress updates, and toggleable F-bar projection.
3. Time Integration & Validation Target:
     Applies uniform initial transverse velocity v_z(0) = v0 in the Mode I ductile
     bending-membrane regime (v0 = 40, 70, 100 m/s), advancing to t_end = 1.2 ms
     and benchmarking permanent deflection W_f / H against Jones (2012) finite-
     deflection theory and standard vs. F-bar Hex8 locking ablation.
"""

from pathlib import Path
import csv
import time

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh
from dolfinx.fem import petsc

from materials.vumat_material import VUMATMaterialModel
from preprocessing.config import MaterialConfig
from preprocessing.fem_fields import FieldBuilder
from solvers.explicit_forces import ExplicitForceAssembler


def build_quarter_beam_hex8(
    comm: MPI.Comm,
    half_span: float = 0.100,
    half_width: float = 0.0127,
    thickness: float = 0.00635,
    n_x: int = 40,
    n_y: int = 4,
    n_z: int = 4,
):
    """
    Build a structured 3D Hex8 quarter-symmetry mesh of the clamped beam.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator across which the DOLFINx mesh is partitioned.
    half_span : float
        Half-span L (m), with midspan at x = 0 and clamped support at x = L.
    half_width : float
        Half-width b/2 (m), with symmetry plane at y = 0.
    thickness : float
        Full beam thickness H (m), spanning z in [-H/2, H/2].
    n_x, n_y, n_z : int
        Element divisions along length, half-width, and thickness.

    Returns
    -------
    dolfinx.mesh.Mesh
        Distributed 3D hexahedral mesh.
    """
    # --- 1. Create structured Hex8 box on [0, L] x [0, b/2] x [-H/2, H/2] ---
    return mesh.create_box(
        comm,
        [[0.0, 0.0, -0.5 * thickness], [half_span, half_width, 0.5 * thickness]],
        [n_x, n_y, n_z],
        cell_type=mesh.CellType.hexahedron,
    )


def jones_rigid_plastic_deflection(v0: float, half_span: float, thickness: float, rho: float, sigma0: float) -> float:
    """
    Finite-deflection rigid-plastic permanent midpoint deflection W_f / H for a
    fully clamped beam under uniform impulsive velocity v0 (Jones, 2012, Ch. 7):
      W_f / H = 0.5 * (sqrt(1 + 3*lambda / 4) - 1),  lambda = 4*rho*v0^2*L^2 / (sigma0*H^2).
    """
    lam = 4.0 * rho * (v0 ** 2) * (half_span ** 2) / (sigma0 * (thickness ** 2))
    return 0.5 * (np.sqrt(1.0 + 0.75 * lam) - 1.0)


def run_clamped_beam(
    v0: float = 70.0,
    f_bar: bool = True,
    bulk_viscosity: bool = False,
    n_x: int = 40,
    n_y: int = 4,
    n_z: int = 4,
    t_end: float = 1.2e-3,
    cfl: float = 0.45,
    output_dir: Path = Path("output/clamped_beam"),
):
    """
    Execute the 3D Al 6061-T6 impulsively loaded clamped beam benchmark.

    Method:
1. Constructs the quarter-symmetry Hex8 beam (L = 100 mm, b/2 = 12.7 mm, H = 6.35 mm)
         and configures adiabatic Al 6061-T6 Johnson-Cook plasticity (Lesuer et al., 2001).
2. Enforces midspan symmetry (u_x = 0 on x = 0), width symmetry (u_y = 0 on y = 0),
         and fully clamped support (u = 0 on x = L), with uniform initial transverse
         velocity v_z = v0 on all free nodes.
3. Advances to t_end = 1.2 ms via stretch-adaptive central differences, exporting
         midpoint deflection w_mid(t), W_f / H, and discrete energy balance to CSV.
    """
    # --- 1. Build quarter-symmetry 3D Hex8 beam mesh ---
    comm = MPI.COMM_WORLD
    half_span = 0.100     # L = 100 mm (full span 2L = 200 mm)
    half_width = 0.0127   # b/2 = 12.7 mm (full width b = 25.4 mm)
    thickness = 0.00635   # H = 6.35 mm (1/4 inch)

    domain = build_quarter_beam_hex8(
        comm, half_span=half_span, half_width=half_width, thickness=thickness,
        n_x=n_x, n_y=n_y, n_z=n_z,
    )
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    # --- 2. Configure adiabatic Al 6061-T6 Johnson-Cook model (Lesuer et al., 2001) ---
    rho = 2700.0
    E = 69.0e9
    nu = 0.33
    A_jc = 324.0e6
    material = MaterialConfig(rho=rho, E=E, nu=nu)
    model = VUMATMaterialModel.from_johnson_cook(
        material,
        E=E, nu=nu, A=A_jc, B=114.0e6, n=0.42, C=0.002,
        m=1.34, T_ref=293.0, T_melt=925.0, cp=896.0, chi=0.9,
        ndim=3,
    )

    # --- 3. Initialize finite-strain fields and explicit force assembler ---
    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(
        domain, facet_tags, fields, model, material,
        f_bar=f_bar, bulk_viscosity=bulk_viscosity,
    )
    assembler.build_cached_forms(u)

    bs = fields.V.dofmap.index_map_bs
    n_nodes_owned = fields.V.dofmap.index_map.size_local
    n_owned = n_nodes_owned * bs
    m_owned = assembler.m_array[:n_owned]

    # --- 4. Identify symmetry/clamped boundary DOFs and initial impulsive velocity ---
    coords = fields.V.tabulate_dof_coordinates()[:n_nodes_owned]
    tol = 1e-9
    fixed_x_sym = np.where(np.abs(coords[:, 0]) < tol)[0] * bs + 0
    fixed_y_sym = np.where(np.abs(coords[:, 1]) < tol)[0] * bs + 1
    clamped_nodes = np.where(np.abs(coords[:, 0] - half_span) < tol)[0]
    fixed_clamped = np.concatenate([clamped_nodes * bs + d for d in range(3)])
    fixed_dofs = np.unique(np.concatenate([fixed_x_sym, fixed_y_sym, fixed_clamped]))

    # Midspan neutral-axis probe node (x = 0, y = 0, z = 0)
    mid_nodes = np.where(
        (np.abs(coords[:, 0]) < tol)
        & (np.abs(coords[:, 1]) < tol)
        & (np.abs(coords[:, 2]) < tol)
    )[0]

    v_owned = np.zeros((n_nodes_owned, 3), dtype=np.float64)
    v_owned[:, 2] = v0
    v_owned = v_owned.reshape(-1)
    v_owned[fixed_dofs] = 0.0

    # --- 5. Compute initial kinetic energy, dilatational wave speed, and base CFL step ---
    ke0 = comm.allreduce(0.5 * float(np.dot(m_owned, v_owned * v_owned)), op=MPI.SUM)

    c_d = np.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu)))
    h_min = min(half_span / n_x, half_width / n_y, thickness / n_z)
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

    wf_jones = jones_rigid_plastic_deflection(v0, half_span, thickness, rho, A_jc)
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Clamped Beam 3D | Hex8 cells: {n_cells_global} | v0={v0:.0f} m/s | "
            f"F-bar={f_bar} | dt_0: {dt_base:.3e} s | KE_0: {ke0:.3f} J | "
            f"Jones W_f/H: {wf_jones:.2f}"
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

        u.x.array[:n_owned] += dt * v_half
        u.x.array[fixed_dofs] = 0.0
        u.x.scatter_forward()

        t += dt
        step += 1

        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=t, totaltime=t
        )

        with assembler.f_int.localForm() as loc:
            loc.set(0.0)
        petsc.assemble_vector(assembler.f_int, assembler.internal_form)
        assembler.f_int.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
        )

        a_owned = -assembler.f_int.array[:n_owned] / m_owned
        a_owned[fixed_dofs] = 0.0

        dt_mid = 0.5 * (dt_prev + dt)
        v_sync = v_half + 0.5 * dt * a_owned
        v_half = v_half + dt_mid * a_owned
        v_half[fixed_dofs] = 0.0
        dt_prev = dt

        # --- 8. Sample midpoint deflection and discrete energy balance ---
        if step < 10 or step % 40 == 0 or t >= t_end - 1e-15:
            ke = comm.allreduce(0.5 * float(np.dot(m_owned, v_sync * v_sync)), op=MPI.SUM)
            ie, pd, _, _ = assembler.compute_internal_energy(state)

            u_nodes = u.x.array[:n_owned].reshape(-1, 3)
            w_local = float(u_nodes[mid_nodes[0], 2]) if len(mid_nodes) > 0 else 0.0
            has_mid = 1 if len(mid_nodes) > 0 else 0
            w_mid = comm.allreduce(w_local, op=MPI.SUM) / max(comm.allreduce(has_mid, op=MPI.SUM), 1)
            rel_err = abs((ke + ie) - ke0) / max(ke0, 1e-12)

            history.append((t, w_mid, w_mid / thickness, ke, ie, pd, rel_err, lam_min))
            if comm.rank == 0 and (step < 10 or step % 400 == 0 or t >= t_end - 1e-15):
                print(
                    f"step={step:5d} t={t*1e3:5.3f} ms | "
                    f"w_mid={w_mid*1e3:6.2f} mm (w/H={w_mid/thickness:4.2f}) | "
                    f"KE={ke:6.2f} IE={ie:6.2f} PD={pd:6.2f} | err={rel_err:.2e}"
                )

    # --- 9. Export CSV time history ---
    t_wall = time.perf_counter() - t_wall_start
    if comm.rank == 0:
        tag = f"v{int(v0)}_fbar{int(f_bar)}"
        csv_path = output_dir / f"clamped_beam_{tag}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t_s", "w_mid_m", "w_over_H", "KE_J", "IE_J", "PD_J", "energy_rel_err", "lambda_min"])
            writer.writerows(history)
        w_max = max(row[2] for row in history)
        print(f"\nCompleted {step} steps in {t_wall:.2f} s -> {csv_path}")
        print(f"Peak w_mid/H = {w_max:.2f} | Jones (2012) rigid-plastic W_f/H = {wf_jones:.2f}\n")


def run_ablation():
    """Run velocity sweep (40, 70, 100 m/s with F-bar) + standard Hex8 locking check at 70 m/s."""
    cases = [
        (40.0, True),
        (70.0, False),
        (70.0, True),
        (100.0, True),
    ]
    for v0_val, f_bar_val in cases:
        run_clamped_beam(v0=v0_val, f_bar=f_bar_val)


if __name__ == "__main__":
    run_ablation()