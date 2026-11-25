import numpy as np
from mpi4py import MPI
from dolfinx import mesh

from src.preprocessing.config import MaterialConfig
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

    # Pure 3D rigid rotation must produce zero co-rotational strain increment
    deps = corotational_strain_increment(F_old, F_new, dim=3)
    assert np.allclose(deps, 0.0, atol=1e-13)

    # PK1 pull-back of a rotated hydrostatic stress sigma = p*I gives P = p*R
    p = -10.0
    s_hat = np.array([[p, p, p, 0.0, 0.0, 0.0]])
    P, sigma = corotational_to_pk1(s_hat, F_new, R_rec, J_rec, dim=3)
    assert np.allclose(sigma.reshape(3, 3), p * np.eye(3), atol=1e-12)
    assert np.allclose(P.reshape(3, 3), p * R2, atol=1e-12)


def test_3d_hex8_single_element_uniaxial_compression():
    from dolfinx import fem, mesh
    from tests.test_finite_strain_single_element import _make_foam_config

    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    material = _make_foam_config()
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

    # Drive 50% uniaxial compression along x in 50 increments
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

    s_xx = np.mean(state["stress"][:, :, 0])
    ie, pd, _, _ = assembler.compute_internal_energy(state)
    assert s_xx < 0.0
    assert ie > 0.0
    assert pd >= 0.0
    assert np.isclose(assembler.lambda_min_local, 0.5, atol=1e-12)