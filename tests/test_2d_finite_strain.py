"""
2D finite-strain (NLGEOM=ON) single-element verification suite for Q1 quadrilaterals.

Tests conducted:
  1. test_finite_strain_rigid_body_rotation      -- Frame indifference (objectivity) under 45 deg rotation.
  2. test_finite_strain_large_uniaxial_compression -- 60% nominal compression and deformed-area PK1 forces.
  3. test_finite_strain_uniaxial_tension          -- 20% nominal tension and deformed-area PK1 force balance.
  4. test_finite_strain_hydrostatic_compression   -- 30% equibiaxial plane-strain symmetry and PK1 tractions.
  5. test_finite_strain_simple_shear              -- Finite shear (gamma=0.5) Green-Naghdi push-forward & PK1.
  6. test_finite_strain_cyclic_loading_dissipation -- Non-negative plastic work and spring-back residual stress.
  7. test_finite_strain_prestrained_rotation_objectivity -- Spatial Cauchy objectivity over 0..180 deg rotation.
"""

import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

from src.preprocessing.config import MaterialConfig
from src.preprocessing.constants import PROXIMALEND
from src.preprocessing.fem_fields import FieldBuilder
from src.materials.vumat_material import VUMATMaterialModel
from src.solvers.explicit_forces import ExplicitForceAssembler


def _build_single_element_assembler(material: MaterialConfig):
    """Build a 1 m x 1 m finite-strain Q1 element coupled to vumat_df.f."""
    # --- 1. Mesh and boundary tagging ---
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

    # --- 2. Function spaces and cached weak forms ---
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

    # --- 3. Quadrature-point state dictionary ---
    num_cells = domain.topology.index_map(domain.topology.dim).size_local
    n_qp = assembler.n_qp
    constitutive_state = {
        "stress": np.zeros((num_cells, n_qp, 6), dtype=np.float64),
        "statev": np.zeros((num_cells, n_qp, material_model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((num_cells, n_qp), dtype=np.float64),
        "enerinelas": np.zeros((num_cells, n_qp), dtype=np.float64),
        "density": np.full((num_cells, n_qp), material.rho, dtype=np.float64),
    }
    return fields, assembler, u, constitutive_state


def test_finite_strain_rigid_body_rotation(foam_material):
    """
    Verify material frame indifference (objectivity) under a 45 deg planar rotation.

    Method: Imposes exact rigid-body rotation u = (Q(45 deg) - I) * X on a unit Q1
    element and evaluates co-rotational VUMAT stress and assembled internal forces.
    Passing criteria: Max co-rotational stress and nodal internal force < 1e-13 * E.
    """
    fields, assembler, u, constitutive_state = _build_single_element_assembler(foam_material)

    # --- 1. Impose exact 45-degree rigid-body rotation ---
    theta = np.deg2rad(45.0)
    c, s = np.cos(theta), np.sin(theta)
    u.interpolate(
        lambda x: np.vstack(((c - 1.0) * x[0] - s * x[1], s * x[0] + (c - 1.0) * x[1]))
    )

    # --- 2. Evaluate constitutive update and internal force vector ---
    assembler.update_stress_with_vumat(dt=1.0e-6, constitutive_state=constitutive_state)
    f_int = assembler.assemble_internal_force()

    # --- 3. Passing criteria: machine-precision zero spurious stress and force ---
    tol_stress = 1.0e-13 * assembler.material.E
    assert np.allclose(constitutive_state["stress"], 0.0, atol=tol_stress)
    assert np.allclose(f_int.array, 0.0, atol=tol_stress)


def test_finite_strain_large_uniaxial_compression(foam_material):
    """
    Verify 60% nominal uniaxial compression and deformed-area PK1 nodal forces.

    Method: Drives F_11 from 1.0 to 0.4 over 200 uniform increments (F_22 = 1.0)
    and integrates nodal internal forces on the right and top boundaries.
    Passing criteria: Self-equilibrated forces (atol=1e-6), right-edge x-force
    equals sig_xx * 1.0 (rtol=1e-6), and top-edge y-force equals F_11 * sig_yy (rtol=1e-6).
    """
    fields, assembler, u, constitutive_state = _build_single_element_assembler(foam_material)

    # --- 1. Incremental compressive loading to F_11 = 0.4 ---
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

    # --- 2. Assemble nodal internal forces ---
    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    # --- 3. Passing criteria: global equilibrium and exact PK1 boundary tractions ---
    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    F11 = 1.0 + target_disp
    sig_xx = np.mean(constitutive_state["stress"][:, :, 0])
    sig_yy = np.mean(constitutive_state["stress"][:, :, 1])

    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    top_nodes = np.isclose(coords[:, 1], 1.0)

    # Right edge length remains 1.0 -> total x-force equals sig_xx * 1.0
    assert np.isclose(np.sum(f_arr[right_nodes, 0]), sig_xx * 1.0, rtol=1e-6)

    # Top edge length shrinks to F11 -> total y-force equals F11 * sig_yy
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), F11 * sig_yy, rtol=1e-6)
    
    assert sig_xx < 0.0


def test_finite_strain_uniaxial_tension(foam_material):
    """
    Verify 20% nominal uniaxial tension and deformed-area PK1 force balance (Holzapfel, 2000, Ch. 3).

    Method: Drives F_11 from 1.0 to 1.2 over 100 increments (F_22 = 1.0) and checks
    boundary traction integration against P = J * sigma * F^(-T).
    Passing criteria: sig_xx > 0, self-equilibrium (atol=1e-6), right-edge x-force
    equals sig_xx * 1.0 (rtol=1e-6), and top-edge y-force equals F_11 * sig_yy (rtol=1e-6).
    """
    fields, assembler, u, constitutive_state = _build_single_element_assembler(foam_material)

    # --- 1. Incremental tensile loading to F_11 = 1.2 ---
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

    # --- 2. Assemble nodal forces and check equilibrium ---
    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    # --- 3. Passing criteria: tensile stress sign and deformed-area PK1 tractions ---
    F11 = 1.0 + target_disp
    sig_xx = np.mean(constitutive_state["stress"][:, :, 0])
    sig_yy = np.mean(constitutive_state["stress"][:, :, 1])

    assert sig_xx > 0.0

    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    top_nodes = np.isclose(coords[:, 1], 1.0)

    assert np.isclose(np.sum(f_arr[right_nodes, 0]), sig_xx * 1.0, rtol=1e-6)
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), F11 * sig_yy, rtol=1e-6)


def test_finite_strain_hydrostatic_compression(foam_material):
    """
    Verify 30% equibiaxial plane-strain compression symmetry and PK1 force balance.

    Method: Drives F_11 = F_22 from 1.0 to 0.7 over 150 increments and evaluates
    in-plane normal stress symmetry, shear suppression, and deformed edge forces.
    Passing criteria: sig_xx == sig_yy (rtol=1e-12), |sig_xy| < 1e-6, global force
    balance (atol=1e-6), and edge forces equal F_diag * sig_ii (rtol=1e-6).
    """
    fields, assembler, u, constitutive_state = _build_single_element_assembler(foam_material)

    # --- 1. Incremental equibiaxial compression to F_11 = F_22 = 0.7 ---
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

    # --- 2. Assemble nodal forces and inspect stress symmetry ---
    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    F_diag = 1.0 + target_disp
    sig_xx = np.mean(constitutive_state["stress"][:, :, 0])
    sig_yy = np.mean(constitutive_state["stress"][:, :, 1])
    sig_xy = np.mean(constitutive_state["stress"][:, :, 3])

    # --- 3. Passing criteria: isotropic normal stresses, zero shear, exact PK1 forces ---
    assert np.isclose(sig_xx, sig_yy, rtol=1e-12)
    assert np.isclose(sig_xy, 0.0, atol=1e-6)

    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    top_nodes = np.isclose(coords[:, 1], 1.0)

    assert np.isclose(np.sum(f_arr[right_nodes, 0]), F_diag * sig_xx, rtol=1e-6)
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), F_diag * sig_yy, rtol=1e-6)
    assert sig_xx < 0.0


def test_finite_strain_simple_shear(foam_material):
    """
    Verify finite simple shear with Green-Naghdi rotation and PK1 pull-back (Hughes & Winget, 1980).

    Method: Imposes u_x = gamma * Y up to gamma_max = 0.5 over 200 steps, pushes
    co-rotational stress forward via sigma = R * sigma_hat * R^T, and verifies
    nodal forces against P = J * sigma * F^(-T).
    Passing criteria: Self-equilibrium (atol=1e-6), top-edge forces (sig_xy, sig_yy),
    and right-edge forces (sig_xx - gamma*sig_xy, sig_xy - gamma*sig_yy) within rtol=1e-6.
    """
    fields, assembler, u, constitutive_state = _build_single_element_assembler(foam_material)

    # --- 1. Incremental simple shear to gamma_max = 0.5 ---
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

    # --- 2. Assemble nodal forces and read spatial Cauchy stress ---
    f_int = assembler.assemble_internal_force()
    f_arr = f_int.array.reshape(-1, 2)

    assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-6)

    sig_spatial = assembler.sigma_dg.x.array[:4]
    sig_xx, sig_xy, _, sig_yy = sig_spatial

    coords = fields.V.tabulate_dof_coordinates()
    top_nodes = np.isclose(coords[:, 1], 1.0)
    right_nodes = np.isclose(coords[:, 0], 1.0)

    # --- 3. Passing criteria: exact PK1 components for F = [[1, gamma], [0, 1]] ---
    assert np.isclose(np.sum(f_arr[top_nodes, 0]), sig_xy, rtol=1e-6)
    assert np.isclose(np.sum(f_arr[top_nodes, 1]), sig_yy, rtol=1e-6)
    assert np.isclose(
        np.sum(f_arr[right_nodes, 0]), sig_xx - gamma_max * sig_xy, rtol=1e-6
    )
    assert np.isclose(
        np.sum(f_arr[right_nodes, 1]), sig_xy - gamma_max * sig_yy, rtol=1e-6
    )
    assert abs(sig_xy) > 0.0


def test_finite_strain_cyclic_loading_dissipation(foam_material):
    """
    Verify thermodynamic plastic dissipation and residual stress under cyclic compaction.

    Method: Compresses the foam element to 40% nominal strain (150 steps) and unloads
    back to zero nominal displacement (150 steps) using Deshpande-Fleck plasticity.
    Passing criteria: Specific inelastic energy is monotonically non-decreasing
    (delta >= -1e-12), strictly positive at peak load, and leaves tensile residual
    stress (sig_xx > 0) upon returning to u_x = 0.
    """
    fields, assembler, u, constitutive_state = _build_single_element_assembler(foam_material)

    n_load = 150
    n_unload = 150
    target_disp = -0.4
    dt = 1.0e-6

    prev_inelas = 0.0
    step_count = 0

    # --- 1. Compressive loading phase into plastic compaction ---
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

    # --- 2. Unloading phase back to zero nominal displacement ---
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

    # --- 3. Passing criteria: permanent compaction induces tensile residual stress ---
    sig_xx_final = float(np.mean(constitutive_state["stress"][:, :, 0]))
    assert sig_xx_final > 0.0

def test_finite_strain_prestrained_rotation_objectivity(foam_material):
    """
    Verify spatial Cauchy stress frame indifference sigma(theta) = R(theta) * sigma_0 * R(theta)^T
    for an anisotropic pre-strained Q1 element rotated through theta in [0, 180] deg.
    """
    fields, assembler, u, constitutive_state = _build_single_element_assembler(foam_material)
    dt = 1.0e-6

    # --- 1. Apply small elastic uniaxial pre-strain (anisotropic stress state) ---
    eps0 = 1.0e-4
    F0 = np.array([[1.0 + eps0, 0.0], [0.0, 1.0]], dtype=np.float64)
    u.interpolate(lambda x: np.vstack((eps0 * x[0], np.zeros_like(x[1]))))
    assembler.update_stress_with_vumat(
        dt=dt, constitutive_state=constitutive_state, steptime=dt, totaltime=dt
    )
    sig0 = assembler.sigma_dg.x.array[:4].reshape(2, 2).copy()
    sig0_norm = float(np.max(np.abs(sig0)))
    assert sig0_norm > 0.0
    assert abs(sig0[0, 0] - sig0[1, 1]) > 0.0

    # --- 2. Superimpose rigid-body rotations through 180 deg in 15 deg steps ---
    for idx, deg in enumerate(range(15, 181, 15), start=2):
        th = np.deg2rad(float(deg))
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        A = R @ F0 - np.eye(2)
        u.interpolate(
            lambda x, A=A: np.vstack((A[0, 0] * x[0] + A[0, 1] * x[1], A[1, 0] * x[0] + A[1, 1] * x[1]))
        )
        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=constitutive_state, steptime=idx * dt, totaltime=idx * dt
        )
        sig_num = assembler.sigma_dg.x.array[:4].reshape(2, 2)
        sig_exact = R @ sig0 @ R.T
        assert np.allclose(sig_num, sig_exact, rtol=1e-12, atol=1.0e-13 * assembler.material.E)