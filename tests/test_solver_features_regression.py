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
from src.solvers.kinematics import apply_f_bar, corotational_strain_increment_3d
from src.materials.vumat_material import VUMATMaterialModel
from src.preprocessing.fem_fields import FieldBuilder
from src.solvers.explicit_forces import ExplicitForceAssembler


def test_f_bar_constant_jacobian():
    """
    Verify apply_f_bar against analytical cell-mean J_bar and F_iso invariance in
    3D (Hex8) and 2D (Quad4), plus end-to-end Hex8 volumetric locking relief and
    assembled nodal internal-force self-equilibrium (de Souza Neto et al., 1996).
    """
    # --- 1. Independent check of cell-mean J_bar and isochoric invariance (3D & 2D) ---
    rng = np.random.default_rng(42)
    for dim, n_qp in ((3, 8), (2, 4)):
        F = np.eye(dim)[None, None, :, :] + 0.05 * rng.standard_normal((4, n_qp, dim, dim))
        J = np.linalg.det(F)
        J_bar_expected = np.broadcast_to(np.mean(J, axis=1, keepdims=True), (4, n_qp))

        F_bar_flat, J_bar = apply_f_bar(F.reshape(4, n_qp, dim * dim), dim=dim)
        F_bar = F_bar_flat.reshape(4, n_qp, dim, dim)
        det_F_bar = np.linalg.det(F_bar)

        np.testing.assert_allclose(J_bar, J_bar_expected, rtol=1e-12)
        np.testing.assert_allclose(det_F_bar, J_bar_expected, rtol=1e-12)

        F_iso_orig = F / (J[:, :, None, None] ** (1.0 / dim))
        F_iso_bar = F_bar / (det_F_bar[:, :, None, None] ** (1.0 / dim))
        np.testing.assert_allclose(F_iso_bar, F_iso_orig, rtol=1e-12)

    # --- 2. End-to-end Hex8 locking relief and f_int equilibrium on bending mode (nu=0.49) ---
    # u_x = 0.02 * x * (y - 0.5) => J(y) = 1 + 0.02*(y - 0.5) has exact mean J_bar = 1.0
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))
    mat = MaterialConfig(rho=1000.0, E=1.0e9, nu=0.49)
    model = VUMATMaterialModel.from_johnson_cook(mat, E=mat.E, nu=mat.nu, A=1.0e12, ndim=3)

    energies = {}
    force_norms = {}
    for use_fbar in (False, True):
        fields = FieldBuilder(domain, finite_strain=True)
        fields.build()
        u = fem.Function(fields.V)
        asm = ExplicitForceAssembler(
            domain, facet_tags, fields, model, mat, f_bar=use_fbar, bulk_viscosity=False
        )
        asm.build_cached_forms(u)

        coords = fields.V.tabulate_dof_coordinates()
        u_vals = np.zeros_like(coords)
        u_vals[:, 0] = 0.02 * coords[:, 0] * (coords[:, 1] - 0.5)
        u.x.array[:] = u_vals.reshape(-1)
        u.x.scatter_forward()

        st = {
            "stress": np.zeros((1, asm.n_qp, 6), dtype=np.float64),
            "statev": np.zeros((1, asm.n_qp, model.nstatev), dtype=np.float64),
            "enerintern": np.zeros((1, asm.n_qp), dtype=np.float64),
            "enerinelas": np.zeros((1, asm.n_qp), dtype=np.float64),
            "density": np.full((1, asm.n_qp), mat.rho, dtype=np.float64),
        }
        asm.update_stress_with_vumat(dt=1.0e-6, constitutive_state=st, steptime=1.0e-6, totaltime=1.0e-6)
        ie, _, _, _ = asm.compute_internal_energy(st)
        energies[use_fbar] = ie

        f_arr = asm.assemble_internal_force().array.reshape(-1, 3)
        f_max = float(np.max(np.abs(f_arr)))
        assert np.all(np.isfinite(f_arr)) and f_max > 0.0
        assert np.allclose(np.sum(f_arr, axis=0), 0.0, atol=1e-12 * f_max)
        force_norms[use_fbar] = float(np.linalg.norm(f_arr))

    assert energies[True] > 0.0
    assert energies[True] < 0.5 * energies[False], "F-bar must relieve spurious volumetric locking"
    assert force_norms[True] < 0.5 * force_norms[False], "F-bar must relieve locked nodal forces"

def test_bulk_viscosity_dissipative_and_pure_state():
    """
    Verify exact linear + quadratic bulk viscosity pressure in compression,
    compression-only quadratic cutoff in expansion, zero activation in isochoric
    shear, and uncontaminated constitutive stress state (Wilkins, 1980).
    """
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    mat = MaterialConfig(rho=8960.0, E=124.0e9, nu=0.34)
    model = VUMATMaterialModel.from_johnson_cook(mat, E=124.0e9, nu=0.34, A=1.0e12, ndim=3)
    dt = 1.0e-6

    def _eval(disp_fn, bulk_viscosity: bool, b1: float = 0.06, b2: float = 1.2):
        fields = FieldBuilder(domain, finite_strain=True)
        fields.build()
        u = fem.Function(fields.V)
        asm = ExplicitForceAssembler(
            domain, facet_tags, fields, model, mat,
            f_bar=False, bulk_viscosity=bulk_viscosity, b1=b1, b2=b2,
        )
        asm.build_cached_forms(u)

        st = {
            "stress": np.zeros((1, asm.n_qp, 6), dtype=np.float64),
            "statev": np.zeros((1, asm.n_qp, model.nstatev), dtype=np.float64),
            "enerintern": np.zeros((1, asm.n_qp), dtype=np.float64),
            "enerinelas": np.zeros((1, asm.n_qp), dtype=np.float64),
            "density": np.full((1, asm.n_qp), mat.rho, dtype=np.float64),
        }
        coords = fields.V.tabulate_dof_coordinates()
        u.x.array[:] = disp_fn(coords).reshape(-1)
        u.x.scatter_forward()

        asm.update_stress_with_vumat(dt=dt, constitutive_state=st, steptime=dt, totaltime=dt)
        p_spatial = float(np.trace(asm.sigma_dg.x.array.reshape(3, 3)) / 3.0)
        p_constit = float(np.mean(np.sum(st["stress"][0, :, :3], axis=1) / 3.0))
        L_e_0 = float(np.asarray(asm.L_e_cells).ravel()[0])
        return p_spatial, p_constit, st["stress"], L_e_0, float(asm.c_d)

    # --- 1. Uniaxial compression (eps_x = -0.01, J_new = 0.99, J_mid = 0.995) ---
    disp_comp = lambda c: np.column_stack((-0.01 * c[:, 0], np.zeros(len(c)), np.zeros(len(c))))
    p_sp_off, p_co_off, st_off, L_e_0, c_d = _eval(disp_comp, bulk_viscosity=False)
    p_sp_lin, p_co_lin, _, _, _ = _eval(disp_comp, bulk_viscosity=True, b1=0.06, b2=0.0)
    p_sp_quad, p_co_quad, _, _, _ = _eval(disp_comp, bulk_viscosity=True, b1=0.0, b2=1.2)
    p_sp_tot, p_co_tot, st_tot, _, _ = _eval(disp_comp, bulk_viscosity=True, b1=0.06, b2=1.2)

    assert np.isclose(p_sp_off, p_co_off, rtol=1e-12)
    np.testing.assert_allclose(st_tot, st_off, rtol=1e-12, atol=1e-12)

    F_old = np.eye(3, dtype=np.float64).reshape(1, 1, 9)
    F_comp = np.diag([0.99, 1.0, 1.0]).reshape(1, 1, 9)
    eps_v_dot_c = float(np.sum(corotational_strain_increment_3d(F_old, F_comp)[0, :3]) / dt)
    L_e_c = L_e_0 * (0.99 ** (1.0 / 3.0))
    rho_cur_c = mat.rho / (0.5 * (1.0 + 0.99))

    p_lin_exact = 0.06 * rho_cur_c * c_d * L_e_c * eps_v_dot_c
    p_quad_exact = -(1.2 ** 2) * rho_cur_c * (L_e_c ** 2) * (eps_v_dot_c ** 2)

    assert np.isclose(p_sp_lin - p_co_lin, p_lin_exact, rtol=1e-10)
    assert np.isclose(p_sp_quad - p_co_quad, p_quad_exact, rtol=1e-10)
    assert np.isclose(p_sp_tot - p_co_tot, p_lin_exact + p_quad_exact, rtol=1e-10)

    # --- 2. Uniaxial expansion (eps_x = +0.01, J_new = 1.01, J_mid = 1.005): quadratic term must vanish ---
    disp_exp = lambda c: np.column_stack((0.01 * c[:, 0], np.zeros(len(c)), np.zeros(len(c))))
    p_sp_qexp, p_co_qexp, _, _, _ = _eval(disp_exp, bulk_viscosity=True, b1=0.0, b2=1.2)
    p_sp_texp, p_co_texp, _, _, _ = _eval(disp_exp, bulk_viscosity=True, b1=0.06, b2=1.2)

    F_exp = np.diag([1.01, 1.0, 1.0]).reshape(1, 1, 9)
    eps_v_dot_e = float(np.sum(corotational_strain_increment_3d(F_old, F_exp)[0, :3]) / dt)
    L_e_e = L_e_0 * (1.01 ** (1.0 / 3.0))
    rho_cur_e = mat.rho / (0.5 * (1.0 + 1.01))
    p_lin_exp_exact = 0.06 * rho_cur_e * c_d * L_e_e * eps_v_dot_e

    assert np.isclose(p_sp_qexp, p_co_qexp, rtol=1e-12)
    assert np.isclose(p_sp_texp - p_co_texp, p_lin_exp_exact, rtol=1e-10)

    # --- 3. Isochoric simple shear (tr(deps) = 0): bulk viscosity must vanish ---
    disp_shr = lambda c: np.column_stack((0.01 * c[:, 1], np.zeros(len(c)), np.zeros(len(c))))
    p_sp_shr, p_co_shr, _, _, _ = _eval(disp_shr, bulk_viscosity=True, b1=0.06, b2=1.2)
    assert np.isclose(p_sp_shr - p_co_shr, 0.0, atol=1e-6)

def test_vumat_jc_adiabatic_heating():
    """Verify adiabatic temperature rise, exact JC thermal softening, and softening vs. isothermal."""
    rho, E, nu = 8960.0, 124.0e9, 0.34
    A, B, n, C, epsdot0 = 90.0e6, 292.0e6, 0.31, 0.025, 1.0
    m, T_ref, T_melt, cp, chi = 1.09, 293.0, 1356.0, 383.0, 0.9
    mat = MaterialConfig(rho=rho, E=E, nu=nu)

    model_ad = VUMATMaterialModel.from_johnson_cook(
        mat, E=E, nu=nu, A=A, B=B, n=n, C=C, m=m,
        T_ref=T_ref, T_melt=T_melt, cp=cp, chi=chi, ndim=3,
    )
    model_iso = VUMATMaterialModel.from_johnson_cook(
        mat, E=E, nu=nu, A=A, B=B, n=n, C=C, m=0.0, ndim=3,
    )

    def _run_path(model, n_steps=300, dt=1.0e-6):
        stress = np.zeros((1, 6), dtype=np.float64)
        state = np.zeros((1, model.nstatev), dtype=np.float64)
        e_int = np.zeros(1, dtype=np.float64)
        e_inel = np.zeros(1, dtype=np.float64)
        s_inc = np.array([[-0.001, 0.0005, 0.0005, 0.0, 0.0, 0.0]], dtype=np.float64)
        T_prev = T_ref
        for step in range(1, n_steps + 1):
            if model.nstatev >= 3 and state[0, 2] > 0.0:
                T_prev = float(state[0, 2])
            stress, state, e_int, e_inel = model.stress_and_state_update(
                straininc_voigt=s_inc, stressold_voigt=stress, stateold=state,
                enerinternold=e_int, enerinelasold=e_inel,
                density=np.array([rho], dtype=np.float64),
                dt=dt, steptime=step * dt, totaltime=step * dt,
            )
        s = stress[0]
        p = (s[0] + s[1] + s[2]) / 3.0
        d = np.array([s[0] - p, s[1] - p, s[2] - p, s[3], s[4], s[5]])
        q_vm = float(np.sqrt(1.5 * (np.sum(d[:3] ** 2) + 2.0 * np.sum(d[3:] ** 2))))
        return stress, state, e_int[0], e_inel[0], q_vm, T_prev

    s_ad, st_ad, eint_ad, einel_ad, q_ad, T_prev = _run_path(model_ad)
    _, _, _, _, q_iso, _ = _run_path(model_iso)

    assert np.all(np.isfinite(s_ad))
    assert st_ad[0, 0] > 0.25
    assert 0.0 < einel_ad <= eint_ad * (1.0 + 1e-12)

    # 1. Exact Taylor-Quinney temperature rise in STATEV(3)
    T_final = float(st_ad[0, 2])
    T_expected = T_ref + (chi / cp) * einel_ad
    assert T_final > T_ref + 15.0
    assert np.isclose(T_final, T_expected, rtol=1e-12)

    # 2. Exact lagged-temperature Johnson-Cook yield locus at final step
    ep_bar, ep_dot = float(st_ad[0, 0]), float(st_ad[0, 1])
    T_star = (T_prev - T_ref) / (T_melt - T_ref)
    sy_expected = (
        (A + B * (ep_bar ** n))
        * (1.0 + C * np.log(max(ep_dot / epsdot0, 1.0)))
        * (1.0 - (T_star ** m))
    )
    assert np.isclose(q_ad, sy_expected, rtol=1e-6)

    # 3. Adiabatic thermal softening strictly lowers flow stress vs. isothermal
    assert q_ad < q_iso