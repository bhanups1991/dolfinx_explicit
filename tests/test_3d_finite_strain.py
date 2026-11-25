"""
3D finite-strain kinematics, element formulation (Hex8 & Tet4), and objectivity tests.

Tests conducted:
  1. test_3d_kinematics_polar_and_objectivity          -- 3D polar decomposition, zero rotational strain
     increment, and PK1 pull-back P = J * sigma * F^(-T).
  2. test_3d_hex8_single_element_uniaxial_compression -- 50% uniaxial compression on 8-QP Hex8 element.
  3. test_3d_tet4_uniaxial_compression                -- 30% uniaxial compression on 4-QP Tet4 mesh.
  4. test_3d_hex8_rigid_body_rotation                 -- End-to-end 3D Hex8 objectivity under 90 deg rotation.
"""

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh
from dolfinx.fem import petsc

from src.materials.vumat_material import VUMATMaterialModel
from src.preprocessing.fem_fields import FieldBuilder
from src.solvers.explicit_forces import ExplicitForceAssembler
from src.solvers.kinematics import (
    corotational_strain_increment,
    corotational_to_pk1,
    min_principal_stretch,
    polar_decomposition,
)


def _rotation_matrix_3d(axis: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues' rotation formula for a proper orthogonal 3x3 matrix."""
    k = axis / np.linalg.norm(axis)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def test_3d_kinematics_polar_and_objectivity():
    """
    Verify 3D polar decomposition, objective strain increment, and PK1 transformation.

    Method: Constructs arbitrary 3D Rodrigues rotations F_old = R_1 and F_new = R_2,
    recovers (R, U, J), evaluates incremental co-rotational strain, and pulls back
    a hydrostatic co-rotational stress state.
    Passing criteria: R = R_2, U = I, J = 1, lambda_min = 1, and |deps| < 1e-13;
    spatial stress sigma = p*I and PK1 stress P = p*R_2 within atol=1e-12.
    """
    # --- 1. Polar decomposition of pure 3D rotation ---
    axis = np.array([1.0, 2.0, -1.5])
    R1 = _rotation_matrix_3d(axis, 0.7)
    R2 = _rotation_matrix_3d(axis, 1.9)

    F_old = R1.reshape(1, 1, 9)
    F_new = R2.reshape(1, 1, 9)

    R_rec, U_rec, J_rec = polar_decomposition(F_new, dim=3)
    assert np.allclose(R_rec.reshape(3, 3), R2, atol=1e-13)
    assert np.allclose(U_rec.reshape(3, 3), np.eye(3), atol=1e-13)
    assert np.isclose(J_rec.item(), 1.0, atol=1e-13)
    assert np.isclose(min_principal_stretch(U_rec, dim=3), 1.0, atol=1e-13)

    # --- 2. Co-rotational strain increment under rigid rotation ---
    deps = corotational_strain_increment(F_old, F_new, dim=3)
    assert np.allclose(deps, 0.0, atol=1e-13)

    # --- 3. PK1 pull-back P = J * sigma * F^(-T) ---
    p = -10.0
    s_hat = np.array([[p, p, p, 0.0, 0.0, 0.0]])
    P, sigma = corotational_to_pk1(s_hat, F_new, R_rec, J_rec, dim=3)
    assert np.allclose(sigma.reshape(3, 3), p * np.eye(3), atol=1e-12)
    assert np.allclose(P.reshape(3, 3), p * R2, atol=1e-12)


def test_3d_hex8_single_element_uniaxial_compression(foam_material):
    """
    Verify 3D Hex8 finite-strain elastoplastic compression up to 50% nominal strain.

    Method: Drives a single 8-Gauss-point hexahedral unit cube to eps_x = -0.50 in 50
    steps coupled to vumat_df.f and integrates global internal and plastic energies.
    Passing criteria: n_qp == 8, sig_xx < 0, IE > 0, PD > 0, and minimum principal
    stretch lambda_min == 0.5 within atol=1e-12.
    """
    # --- 1. Build 3D Hex8 unit cube and assembler ---
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    material = foam_material
    model = VUMATMaterialModel.from_deshpande_fleck(material, ndim=3)

    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(domain, facet_tags, fields, model, material)
    assembler.build_cached_forms(u)
    assert assembler.n_qp == 8

    state = {
        "stress": np.zeros((1, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((1, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "density": np.full((1, assembler.n_qp), material.rho, dtype=np.float64),
    }

    # --- 2. Incremental 50% uniaxial compression along x ---
    n_steps = 50
    dt = 1e-6
    coords = fields.V.tabulate_dof_coordinates()
    for step in range(1, n_steps + 1):
        eps_x = -0.50 * (step / n_steps)
        u_vals = np.zeros((coords.shape[0], 3), dtype=np.float64)
        u_vals[:, 0] = eps_x * coords[:, 0]
        u.x.array[:] = u_vals.reshape(-1)
        u.x.scatter_forward()

        assembler.update_stress_with_vumat(
            dt=dt,
            constitutive_state=state,
            steptime=step * dt,
            totaltime=step * dt,
        )

    # --- 3. Passing criteria: compressive stress, positive energies, exact stretch ---
    s_xx = np.mean(state["stress"][:, :, 0])
    ie, pd, _, _ = assembler.compute_internal_energy(state)
    assert s_xx < 0.0
    assert ie > 0.0
    assert pd > 0.0
    assert np.isclose(assembler.lambda_min_local, 0.5, atol=1e-12)


def test_3d_tet4_uniaxial_compression(foam_material):
    """
    Verify 3D Tet4 finite-strain elastoplastic compression up to 30% nominal strain.

    Method: Subdivides a unit cube into linear tetrahedra (4 quadrature points/cell)
    and drives eps_x = -0.30 over 40 increments using vumat_df.f.
    Passing criteria: n_qp == 4, sig_xx < 0, IE > 0, PD > 0, and lambda_min == 0.7 (atol=1e-12).
    """
    # --- 1. Build 3D Tet4 mesh and assembler ---
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.tetrahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    material = foam_material
    model = VUMATMaterialModel.from_deshpande_fleck(material, ndim=3)

    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(domain, facet_tags, fields, model, material)
    assembler.build_cached_forms(u)
    n_cells = domain.topology.index_map(domain.topology.dim).size_local
    assert assembler.n_qp == 4  # degree-2 quadrature on tetrahedron

    state = {
        "stress": np.zeros((n_cells, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((n_cells, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((n_cells, assembler.n_qp), dtype=np.float64),
        "density": np.full((n_cells, assembler.n_qp), material.rho, dtype=np.float64),
    }

    # --- 2. Incremental 30% uniaxial compression along x ---
    n_steps = 40
    dt = 1e-6
    coords = fields.V.tabulate_dof_coordinates()
    for step in range(1, n_steps + 1):
        eps_x = -0.30 * (step / n_steps)
        u_vals = np.zeros((coords.shape[0], 3), dtype=np.float64)
        u_vals[:, 0] = eps_x * coords[:, 0]
        u.x.array[:] = u_vals.reshape(-1)
        u.x.scatter_forward()

        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=step * dt, totaltime=step * dt
        )

    # --- 3. Passing criteria: compressive stress, positive energies, exact stretch ---
    s_xx = np.mean(state["stress"][:, :, 0])
    ie, pd, _, _ = assembler.compute_internal_energy(state)
    assert s_xx < 0.0
    assert ie > 0.0
    assert pd > 0.0
    assert np.isclose(assembler.lambda_min_local, 0.7, atol=1e-12)


def test_3d_hex8_rigid_body_rotation(foam_material):
    """
    Verify end-to-end 3D Hex8 objectivity under an incremental 90 deg rotation.

    Method: Rotates a 3D Hex8 cube by 90 deg about an oblique axis [1, 2, -1.5]^T in 20
    increments, updates stress via vumat_df.f, and assembles PETSc internal forces.
    Passing criteria: Max stress < 1e-12 * E, max nodal internal force < 1e-12 * E,
    and minimum principal stretch lambda_min == 1.0 within atol=1e-12.
    """
    # --- 1. Build 3D Hex8 unit cube and assembler ---
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    material = foam_material
    model = VUMATMaterialModel.from_deshpande_fleck(material, ndim=3)

    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(domain, facet_tags, fields, model, material)
    assembler.build_cached_forms(u)

    state = {
        "stress": np.zeros((1, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((1, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "density": np.full((1, assembler.n_qp), material.rho, dtype=np.float64),
    }

    # --- 2. Incremental 90-degree 3D rotation ---
    axis = np.array([1.0, 2.0, -1.5])
    coords = fields.V.tabulate_dof_coordinates()
    n_steps = 20
    dt = 1e-6

    for step in range(1, n_steps + 1):
        theta = (0.5 * np.pi) * (step / n_steps)
        R = _rotation_matrix_3d(axis, theta)
        u_vals = coords @ (R - np.eye(3)).T
        u.x.array[:] = u_vals.reshape(-1)
        u.x.scatter_forward()

        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=step * dt, totaltime=step * dt
        )

    # --- 3. Assemble PETSc internal force vector ---
    with assembler.f_int.localForm() as loc:
        loc.set(0.0)
    petsc.assemble_vector(assembler.f_int, assembler.internal_form)
    assembler.f_int.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
    )

    # --- 4. Passing criteria: zero spurious stress/force and unit principal stretch ---
    assert np.max(np.abs(state["stress"])) < 1e-12 * material.E
    assert np.max(np.abs(assembler.f_int.array)) < 1e-12 * material.E
    assert np.isclose(assembler.lambda_min_local, 1.0, atol=1e-12)