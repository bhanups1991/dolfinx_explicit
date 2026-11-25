"""
Discrete energy conservation benchmark for 3D explicit central-difference time integration.

Tests conducted:
  1. test_3d_discrete_energy_conservation -- Verifies symplectic boundedness of total
     mechanical energy (KE + IE) in a free-oscillating 3D finite-strain elastic Hex8 bar
     (Belytschko et al., 2014, Ch. 6; Hughes, 2000).
"""

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh
from dolfinx.fem import petsc

from src.preprocessing.fem_fields import FieldBuilder
from src.preprocessing.config import MaterialConfig
from src.materials.vumat_material import VUMATMaterialModel
from src.solvers.explicit_forces import ExplicitForceAssembler


def run_3d_elastic_bar_explicit(comm, n_steps: int = 250, dt: float = 1e-7):
    """
    Integrate a 3D free-vibrating elastic Hex8 bar with lumped-mass central differences.

    Initializes a 40 mm x 10 mm x 10 mm bar with sinusoidal axial velocity
    v_x(X, 0) = 5.0 * sin(pi * X / L) m/s, advances n_steps using the half-step
    leapfrog velocity scheme, and tracks MPI-reduced KE, IE, PD, and energy drift.
    """
    # --- 1. Build 3D Hex8 bar mesh and high-yield elastic material ---
    domain = mesh.create_box(
        comm,
        [[0.0, 0.0, 0.0], [0.04, 0.01, 0.01]],
        [8, 2, 2],
        cell_type=mesh.CellType.hexahedron,
    )
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    material = MaterialConfig(rho=8960.0, E=124.0e9, nu=0.34)
    # High yield stress (100 GPa) keeps response strictly elastic
    model = VUMATMaterialModel.from_johnson_cook(
        material, E=124.0e9, nu=0.34, A=100.0e9, B=0.0, n=1.0, C=0.0, ndim=3
    )

    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(domain, facet_tags, fields, model, material)
    assembler.build_cached_forms(u)

    bs = fields.V.dofmap.index_map_bs
    n_owned = fields.V.dofmap.index_map.size_local * bs
    m_owned = assembler.m_array[:n_owned]

    # --- 2. Initialize smooth sinusoidal axial velocity mode ---
    coords = fields.V.tabulate_dof_coordinates()
    v_owned = np.zeros((fields.V.dofmap.index_map.size_local, 3), dtype=np.float64)
    v_owned[:, 0] = 5.0 * np.sin(np.pi * coords[: fields.V.dofmap.index_map.size_local, 0] / 0.04)
    v_owned = v_owned.reshape(-1)

    ke0_local = 0.5 * float(np.dot(m_owned, v_owned * v_owned))
    ke0 = comm.allreduce(ke0_local, op=MPI.SUM)

    n_cells = domain.topology.index_map(domain.topology.dim).size_local
    state = {
        "stress": np.zeros((n_cells, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((n_cells, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "density": np.full((n_cells, assembler.n_qp), material.rho, dtype=np.float64),
    }

    # --- 3. Explicit central-difference leapfrog loop ---
    v_half = v_owned.copy()
    max_rel_err = 0.0

    for step in range(1, n_steps + 1):
        u.x.array[:n_owned] += dt * v_half
        u.x.scatter_forward()

        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=step * dt, totaltime=step * dt
        )

        with assembler.f_int.localForm() as loc:
            loc.set(0.0)
        petsc.assemble_vector(assembler.f_int, assembler.internal_form)
        assembler.f_int.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
        )

        a_owned = -assembler.f_int.array[:n_owned] / m_owned
        v_sync = v_half + 0.5 * dt * a_owned
        v_half = v_half + dt * a_owned

        ke = comm.allreduce(0.5 * float(np.dot(m_owned, v_sync * v_sync)), op=MPI.SUM)
        ie, pd, _, _ = assembler.compute_internal_energy(state)
        rel_err = abs((ke + ie) - ke0) / ke0
        max_rel_err = max(max_rel_err, rel_err)

    u_l2 = np.sqrt(comm.allreduce(float(np.dot(u.x.array[:n_owned], u.x.array[:n_owned])), op=MPI.SUM))
    return ke0, ke, ie, pd, max_rel_err, u_l2


def test_3d_discrete_energy_conservation():
    """
    Verify discrete energy conservation over 250 explicit time steps in 3D.

    Method: Runs the 3D elastic bar oscillator and monitors KE(t) + IE(t) vs. KE(0).
    Passing criteria: KE_0 > 0, IE > 0, zero plastic dissipation (PD == 0), and
    maximum relative total energy error max_n |KE^n + IE^n - KE^0| / KE^0 < 1e-3.
    """
    ke0, ke, ie, pd, max_rel_err, _ = run_3d_elastic_bar_explicit(MPI.COMM_WORLD)
    assert ke0 > 0.0
    assert ie > 0.0
    assert pd == 0.0
    assert max_rel_err < 1e-3