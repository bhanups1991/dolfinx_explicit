import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

from src.preprocessing.constants import PROXIMALEND
from src.preprocessing.fem_fields import FieldBuilder
from src.materials.vumat_material import VUMATMaterialModel
from src.solvers.explicit_forces import ExplicitForceAssembler


def test_small_strain_single_element_uniaxial_elastic(foam_material):
    # single 1m x 1m q1 quadrilateral element
    domain = mesh.create_unit_square(
        MPI.COMM_WORLD,
        1,
        1,
        cell_type=mesh.CellType.quadrilateral,
    )

    # tag left boundary x = 0 as proximal end for external force form
    fdim = domain.topology.dim - 1
    left_facets = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.isclose(x[0], 0.0)
    )
    facet_tags = mesh.meshtags(
        domain,
        fdim,
        left_facets,
        np.full(len(left_facets), PROXIMALEND, dtype=np.int32),
    )

    material = foam_material
    fields = FieldBuilder(domain, element_degree=1, finite_strain=False)
    fields.build()

    material_model = VUMATMaterialModel.from_deshpande_fleck(material)
    assembler = ExplicitForceAssembler(
        domain=domain,
        facet_tags=facet_tags,
        fields=fields,
        material_model=material_model,
        material=material,
    )

    u = fem.Function(fields.V, name="u")
    assembler.build_cached_forms(u)

    # apply small uniform uniaxial compression eps_xx = -1e-5
    eps_xx = -1.0e-5
    assembler.du.interpolate(lambda x: np.vstack((eps_xx * x[0], np.zeros_like(x[1]))))
    u.x.array[:] = assembler.du.x.array[:]

    # initialize zero constitutive state for 1 cell and 4 gauss points
    num_cells = domain.topology.index_map(domain.topology.dim).size_local
    n_qp = assembler.n_qp
    constitutive_state = {
        "stress": np.zeros((num_cells, n_qp, 6), dtype=np.float64),
        "statev": np.zeros((num_cells, n_qp, material_model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((num_cells, n_qp), dtype=np.float64),
        "enerinelas": np.zeros((num_cells, n_qp), dtype=np.float64),
        "density": np.full((num_cells, n_qp), material.rho, dtype=np.float64),
    }

    assembler.update_stress_with_vumat(dt=1.0e-7, constitutive_state=constitutive_state)
    f_int = assembler.assemble_internal_force()

    # analytical plane-strain hooke's law stresses
    E, nu = material.E, material.nu
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    sig_xx_exact = (lam + 2.0 * mu) * eps_xx
    sig_yy_exact = lam * eps_xx
    sig_zz_exact = lam * eps_xx

    stress = constitutive_state["stress"]
    assert np.allclose(stress[:, :, 0], sig_xx_exact, rtol=1e-6)
    assert np.allclose(stress[:, :, 1], sig_yy_exact, rtol=1e-6)
    assert np.allclose(stress[:, :, 2], sig_zz_exact, rtol=1e-6)
    assert np.allclose(stress[:, :, 3], 0.0, atol=1e-6)

    # verify nodal internal forces are self-equilibrated
    f_arr = f_int.array.reshape(-1, 2)
    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-8)

    # verify total x-force on right edge equals sig_xx * L_y
    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    assert np.isclose(np.sum(f_arr[right_nodes, 0]), sig_xx_exact * 1.0, rtol=1e-6)