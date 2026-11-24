import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

from src.preprocessing.config import MaterialConfig
from src.preprocessing.constants import PROXIMALEND
from src.preprocessing.fem_fields import FieldBuilder
from src.materials.vumat_material import VUMATMaterialModel
from src.solvers.explicit_forces import ExplicitForceAssembler


def _make_foam_config() -> MaterialConfig:
    # aluminum-foam parameters for single-element finite-strain verification
    E = 1.0e9
    nu = 0.25
    return MaterialConfig(
        rho=500.0,
        E=E,
        nu=nu,
        sigma_pl=10.0e6,
        alpha_df=2.12,
        hardening_params={},
        elas_mod=E,
        elas_pr=nu,
        plas_pr=0.0,
        alfa=2.12,
        beta=1.0,
        rate_mu=1.0e-4,
        rate_eta=1.0,
        var_a=3.444e6,
        var_b=0.511e6,
        var_d=0.05,
        var_e=20,
        var_p=1.5,
        c1=0.0,
        c2=0.0,
        c3=0.0,
        c4=0.0,
        c0=10.0e6,
    )


def _build_single_element_assembler():
    # single 1m x 1m q1 quadrilateral element with finite_strain enabled
    domain = mesh.create_unit_square(
        MPI.COMM_WORLD,
        1,
        1,
        cell_type=mesh.CellType.quadrilateral,
    )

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

    material = _make_foam_config()
    fields = FieldBuilder(domain, element_degree=1, finite_strain=True)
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

    num_cells = domain.topology.index_map(domain.topology.dim).size_local
    n_qp = 4
    constitutive_state = {
        "stress": np.zeros((num_cells, n_qp, 6), dtype=np.float64),
        "statev": np.zeros((num_cells, n_qp, material_model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((num_cells, n_qp), dtype=np.float64),
        "enerinelas": np.zeros((num_cells, n_qp), dtype=np.float64),
        "density": np.full((num_cells, n_qp), material.rho, dtype=np.float64),
    }
    return fields, assembler, u, constitutive_state


def test_finite_strain_rigid_body_rotation():
    # verify zero stress and zero internal force under 45 degree rigid rotation
    fields, assembler, u, constitutive_state = _build_single_element_assembler()

    theta = np.deg2rad(45.0)
    c, s = np.cos(theta), np.sin(theta)
    u.interpolate(
        lambda x: np.vstack(((c - 1.0) * x[0] - s * x[1], s * x[0] + (c - 1.0) * x[1]))
    )

    assembler.update_stress_with_vumat(dt=1.0e-6, constitutive_state=constitutive_state)
    f_int = assembler.assemble_internal_force()

    # scale zero-stress tolerance by elastic modulus (machine precision)
    tol_stress = 1.0e-13 * assembler.material.E
    assert np.allclose(constitutive_state["stress"], 0.0, atol=tol_stress)
    assert np.allclose(f_int.array, 0.0, atol=tol_stress)


def test_finite_strain_large_uniaxial_compression():
    # verify 60 percent nominal compression and deformed-area pk1 nodal forces
    fields, assembler, u, constitutive_state = _build_single_element_assembler()

    n_steps = 200
    target_disp = -0.6
    dt = 1.0e-6

    for step in range(1, n_steps + 1):
        ux_scale = target_disp * (step / n_steps)
        u.interpolate(lambda x: np.vstack((ux_scale * x[0], np.zeros_like(x[1]))))
        assembler.update_stress_with_vumat(
            dt=dt,
            constitutive_state=constitutive_state,
            steptime=step * dt,
            totaltime=step * dt,
        )

    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    # verify nodal forces are self-equilibrated
    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    # verify exact pk1 tractions on deformed right and top edges
    F11 = 1.0 + target_disp
    sig_xx = np.mean(constitutive_state["stress"][:, :, 0])
    sig_yy = np.mean(constitutive_state["stress"][:, :, 1])

    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    top_nodes = np.isclose(coords[:, 1], 1.0)

    # right edge area is unchanged so total x-force equals sig_xx * 1.0
    assert np.isclose(np.sum(f_arr[right_nodes, 0]), sig_xx * 1.0, rtol=1e-6)

    # top edge length shrinks to F11 so total y-force equals F11 * sig_yy
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), F11 * sig_yy, rtol=1e-6)
    
    
    
def test_finite_strain_uniaxial_tension():
    # verify 20 percent uniaxial tension and deformed-area pk1 nodal forces (holzapfel 2000 ch 3)
    fields, assembler, u, constitutive_state = _build_single_element_assembler()

    n_steps = 100
    target_disp = 0.2
    dt = 1.0e-6

    for step in range(1, n_steps + 1):
        ux_scale = target_disp * (step / n_steps)
        u.interpolate(lambda x: np.vstack((ux_scale * x[0], np.zeros_like(x[1]))))
        assembler.update_stress_with_vumat(
            dt=dt,
            constitutive_state=constitutive_state,
            steptime=step * dt,
            totaltime=step * dt,
        )

    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    # verify nodal forces are self-equilibrated
    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    F11 = 1.0 + target_disp
    sig_xx = np.mean(constitutive_state["stress"][:, :, 0])
    sig_yy = np.mean(constitutive_state["stress"][:, :, 1])

    assert sig_xx > 0.0

    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    top_nodes = np.isclose(coords[:, 1], 1.0)

    # right edge area is unchanged and top edge stretches to F11 (holzapfel 2000 ch 3)
    assert np.isclose(np.sum(f_arr[right_nodes, 0]), sig_xx * 1.0, rtol=1e-6)
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), F11 * sig_yy, rtol=1e-6)


def test_finite_strain_hydrostatic_compression():
    # verify equibiaxial plane-strain compression symmetry and pk1 force balance (holzapfel 2000 ch 3)
    fields, assembler, u, constitutive_state = _build_single_element_assembler()

    n_steps = 150
    target_disp = -0.3
    dt = 1.0e-6

    for step in range(1, n_steps + 1):
        scale = target_disp * (step / n_steps)
        u.interpolate(lambda x: np.vstack((scale * x[0], scale * x[1])))
        assembler.update_stress_with_vumat(
            dt=dt,
            constitutive_state=constitutive_state,
            steptime=step * dt,
            totaltime=step * dt,
        )

    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    F_diag = 1.0 + target_disp
    sig_xx = np.mean(constitutive_state["stress"][:, :, 0])
    sig_yy = np.mean(constitutive_state["stress"][:, :, 1])
    sig_xy = np.mean(constitutive_state["stress"][:, :, 3])

    # in-plane isotropy requires sig_xx == sig_yy and zero shear
    assert np.isclose(sig_xx, sig_yy, rtol=1e-12)
    assert np.isclose(sig_xy, 0.0, atol=1e-6)

    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    top_nodes = np.isclose(coords[:, 1], 1.0)

    # both deformed edge lengths shrink to F_diag
    assert np.isclose(np.sum(f_arr[right_nodes, 0]), F_diag * sig_xx, rtol=1e-6)
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), F_diag * sig_yy, rtol=1e-6)


def test_finite_strain_simple_shear():
    # verify finite simple shear with green-naghdi rotation and pk1 traction (hughes & winget 1980, belytschko et al 2014 ch 4)
    fields, assembler, u, constitutive_state = _build_single_element_assembler()

    n_steps = 200
    gamma_max = 0.5
    dt = 1.0e-6

    for step in range(1, n_steps + 1):
        gamma = gamma_max * (step / n_steps)
        u.interpolate(lambda x: np.vstack((gamma * x[1], np.zeros_like(x[1]))))
        assembler.update_stress_with_vumat(
            dt=dt,
            constitutive_state=constitutive_state,
            steptime=step * dt,
            totaltime=step * dt,
        )

    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    # read spatial cauchy stress pushed forward by R (sigma = R * sigma_hat * R^T)
    sig_spatial = assembler.sigma_dg.x.array[:4]
    sig_xx, sig_xy, _, sig_yy = sig_spatial

    coords = fields.V.tabulate_dof_coordinates()
    top_nodes = np.isclose(coords[:, 1], 1.0)
    right_nodes = np.isclose(coords[:, 0], 1.0)

    # for F = [[1, gamma], [0, 1]], P = [[s_xx - gamma*s_xy, s_xy], [s_xy - gamma*s_yy, s_yy]] (holzapfel 2000 ch 3)
    assert np.isclose(np.sum(f_arr[top_nodes, 0]), sig_xy, rtol=1e-6)
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), sig_yy, rtol=1e-6)
    assert np.isclose(
        np.sum(f_arr[right_nodes, 0]), sig_xx - gamma_max * sig_xy, rtol=1e-6
    )
    assert np.isclose(
        np.sum(f_arr[right_nodes, 1]), sig_xy - gamma_max * sig_yy, rtol=1e-6
    )


def test_finite_strain_cyclic_loading_dissipation():
    # verify non-negative plastic dissipation and residual stress under compression-unloading cycle (deshpande & fleck 2000)
    fields, assembler, u, constitutive_state = _build_single_element_assembler()

    n_load = 150
    n_unload = 150
    target_disp = -0.4
    dt = 1.0e-6

    prev_inelas = 0.0
    step_count = 0

    # compressive loading phase into plastic compaction
    for step in range(1, n_load + 1):
        step_count += 1
        ux_scale = target_disp * (step / n_load)
        u.interpolate(lambda x: np.vstack((ux_scale * x[0], np.zeros_like(x[1]))))
        assembler.update_stress_with_vumat(
            dt=dt,
            constitutive_state=constitutive_state,
            steptime=step_count * dt,
            totaltime=step_count * dt,
        )
        cur_inelas = float(np.mean(constitutive_state["enerinelas"]))
        assert cur_inelas >= prev_inelas - 1e-12
        prev_inelas = cur_inelas

    inelas_at_peak = prev_inelas
    assert inelas_at_peak > 0.0

    # unloading phase back to zero nominal displacement
    for step in range(1, n_unload + 1):
        step_count += 1
        ux_scale = target_disp * (1.0 - step / n_unload)
        u.interpolate(lambda x: np.vstack((ux_scale * x[0], np.zeros_like(x[1]))))
        assembler.update_stress_with_vumat(
            dt=dt,
            constitutive_state=constitutive_state,
            steptime=step_count * dt,
            totaltime=step_count * dt,
        )
        cur_inelas = float(np.mean(constitutive_state["enerinelas"]))
        assert cur_inelas >= prev_inelas - 1e-12
        prev_inelas = cur_inelas

    # returning to u = 0 after plastic compaction must produce tensile residual stress
    sig_xx_final = float(np.mean(constitutive_state["stress"][:, :, 0]))
    assert sig_xx_final > 0.0