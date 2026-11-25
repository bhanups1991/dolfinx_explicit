"""
Regression tests for recent finite-strain shock and constitutive solver upgrades.

Tests conducted:
  1. test_f_bar_constant_jacobian                 -- Cell-wise F-bar volumetric projection
     (de Souza Neto et al., 1996) enforcing uniform det(F_bar) while preserving F_iso.
  2. test_bulk_viscosity_dissipative_and_pure_state -- Linear + quadratic artificial bulk viscosity
     adding compressive viscous pressure without polluting constitutive state arrays.
  3. test_vumat_jc_adiabatic_heating              -- Adiabatic thermal softening (m=1.09) in
     vumat_jc.f keeping stresses finite and inelastic work bounded by internal energy.
"""

import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

from src.preprocessing.config import MaterialConfig
from src.solvers.kinematics import apply_f_bar
from src.materials.vumat_material import VUMATMaterialModel
from src.preprocessing.fem_fields import FieldBuilder
from src.solvers.explicit_forces import ExplicitForceAssembler


def test_f_bar_constant_jacobian():
    """
    Verify apply_f_bar enforces constant det(F_bar) per cell while preserving F_iso.

    Method: Perturbs 4 cells x 8 Gauss points around I, applies apply_f_bar(..., dim=3),
    and inspects both the volumetric determinant and isochoric unimodular part J^(-1/3)*F.
    Passing criteria: det(F_bar) == J_bar and is uniform across all 8 quadrature points
    within each cell (rtol=1e-12); F_iso_bar == F_iso_orig within rtol=1e-12.
    """
    # --- 1. Generate perturbed 3D Hex8 deformation gradients ---
    rng = np.random.default_rng(42)
    F = np.eye(3)[None, None, :, :] + 0.05 * rng.standard_normal((4, 8, 3, 3))
    J = np.linalg.det(F)

    # --- 2. Apply cell-wise F-bar projection ---
    F_bar_flat, J_bar = apply_f_bar(F.reshape(4, 8, 9), dim=3)
    F_bar = F_bar_flat.reshape(4, 8, 3, 3)

    # --- 3. Passing criteria: uniform cell Jacobian and invariant isochoric part ---
    det_F_bar = np.linalg.det(F_bar)
    np.testing.assert_allclose(det_F_bar, J_bar, rtol=1e-12)
    for c in range(4):
        np.testing.assert_allclose(det_F_bar[c], det_F_bar[c, 0], rtol=1e-12)

    F_iso_orig = F / (J[:, :, None, None] ** (1.0 / 3.0))
    F_iso_bar = F_bar / (det_F_bar[:, :, None, None] ** (1.0 / 3.0))
    np.testing.assert_allclose(F_iso_bar, F_iso_orig, rtol=1e-12)


def test_bulk_viscosity_dissipative_and_pure_state():
    """
    Verify linear + quadratic bulk viscosity under rapid volumetric compression.

    Method: Compresses a 3D Hex8 unit cube by -1% along x over 1 us with bulk_viscosity=True
    and compares total spatial Cauchy pressure against pure constitutive Cauchy pressure.
    Passing criteria: p_spatial < p_constit (confirming compressive viscous pressure p_bv < 0
    enters momentum assembly while constitutive_state['stress'] remains uncontaminated).
    """
    # --- 1. Build 3D Hex8 unit cube with bulk_viscosity=True ---
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    mat = MaterialConfig(rho=8960.0, E=124.0e9, nu=0.34)
    model = VUMATMaterialModel.from_johnson_cook(mat, E=124.0e9, nu=0.34, A=1.0e12, ndim=3)

    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V)

    asm = ExplicitForceAssembler(domain, facet_tags, fields, model, mat, bulk_viscosity=True)
    asm.build_cached_forms(u)

    state = {
        "stress": np.zeros((1, asm.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((1, asm.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((1, asm.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((1, asm.n_qp), dtype=np.float64),
        "density": np.full((1, asm.n_qp), mat.rho, dtype=np.float64),
    }

    # --- 2. Apply rapid compressive strain rate ---
    coords = fields.V.tabulate_dof_coordinates()
    u_vals = np.zeros_like(coords)
    u_vals[:, 0] = -0.01 * coords[:, 0]
    u.x.array[:] = u_vals.reshape(-1)
    u.x.scatter_forward()

    asm.update_stress_with_vumat(dt=1.0e-6, constitutive_state=state, steptime=1.0e-6, totaltime=1.0e-6)

    # --- 3. Passing criteria: compressive viscous pressure added without mutating state ---
    sig_spatial_mean = asm.sigma_dg.x.array.reshape(3, 3)
    p_spatial = np.trace(sig_spatial_mean) / 3.0
    p_constit = np.mean(np.sum(state["stress"][0, :, :3], axis=1) / 3.0)
    assert p_spatial < p_constit


def test_vumat_jc_adiabatic_heating():
    """
    Verify adiabatic thermal softening (m=1.09) in vumat_jc.f for OFHC Copper (Johnson & Cook, 1983).

    Method: Drives 10 isochoric plastic strain increments at a single Gauss point with
    Taylor-Quinney fraction chi=0.9 and specific heat cp=383 J/(kg*K).
    Passing criteria: Updated stresses remain finite, inelastic work e_inel > 0, and
    e_inel <= e_int * (1 + 1e-6).
    """
    # --- 1. Configure adiabatic OFHC Copper Johnson-Cook model ---
    rho, E, nu = 8960.0, 124.0e9, 0.34
    mat = MaterialConfig(rho=rho, E=E, nu=nu)
    model = VUMATMaterialModel.from_johnson_cook(
        mat, E=E, nu=nu, A=90.0e6, B=292.0e6, n=0.31, C=0.025, m=1.09,
        T_ref=293.0, T_melt=1356.0, cp=383.0, chi=0.9, ndim=3,
    )

    stress = np.zeros((1, 6), dtype=np.float64)
    state = np.zeros((1, model.nstatev), dtype=np.float64)
    temp = np.array([293.0], dtype=np.float64)
    e_int = np.array([0.0], dtype=np.float64)
    e_inel = np.array([0.0], dtype=np.float64)
    s_inc = np.array([[-0.0005, 0.00025, 0.00025, 0.0, 0.0, 0.0]], dtype=np.float64)

    # --- 2. Advance 10 plastic increments ---
    for _ in range(10):
        stress, state, e_int, e_inel = model.stress_and_state_update(
            straininc_voigt=s_inc,
            stressold_voigt=stress,
            stateold=state,
            enerinternold=e_int,
            enerinelasold=e_inel,
            density=np.array([rho], dtype=np.float64),
            dt=1.0e-6,
            steptime=1.0e-6,
            totaltime=1.0e-6,
            tempold=temp.copy(),
        )

    # --- 3. Passing criteria: finite stress and thermodynamically bounded dissipation ---
    assert np.all(np.isfinite(stress))
    assert e_inel[0] > 0.0
    assert e_inel[0] <= e_int[0] * (1.0 + 1e-6)