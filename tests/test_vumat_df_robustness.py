"""
Constitutive and numerical robustness stress-tests for the patched Deshpande-Fleck + Peric
viscoplastic foam VUMAT (vumat_df.f).

Tests conducted:
  1. test_vumat_df_shear_energy_and_readonly     -- Verifies exact elastic shear work, read-only
     immutability of DEFGRADNEW/STRETCHNEW, and zero-initialized accumulators in STATEV(22:23).
  2. test_vumat_df_yield_surface_alpha_coupling  -- Verifies Deshpande-Fleck yield surface aspect
     ratio p_y / tau_y = sqrt(3) / alpha under pure hydrostatic and pure shear loading.
  3. test_vumat_df_peric_rate_sensitivity        -- Verifies Peric viscoplastic overstress rate
     dependence between quasi-static (dt=0.1 s) and dynamic (dt=1 us) compression.
  4. test_vumat_df_deep_densification_convergence -- Verifies Newton-Raphson convergence and state
     monotonicity up to 70% nominal compressive strain in the steep densification regime.
"""

import numpy as np

from src.preprocessing.config import MaterialConfig
from src.materials.vumat_material import VUMATMaterialModel


def _make_df_props(
    E=300.0e6,
    nu=0.25,
    nu_p=0.0,
    alpha=2.12,
    beta=2.12,
    mu=1.0e-4,
    eta=0.2,
    var_a=2.5e6,
    var_b=0.5e6,
    var_d=0.1,
    var_e=1.5,
    var_p=1.0e-2,
):
    """Build a 17-element PROPS vector for vumat_df.f."""
    return np.array(
        [E, nu, nu_p, alpha, beta, mu, eta, var_a, var_b, var_d, var_e, var_p,
         0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )


def _make_df_model(rho=270.0, E=300.0e6, nu=0.25, ndim=3, **prop_kwargs):
    """Instantiate a 3D VUMATMaterialModel configured with custom Deshpande-Fleck properties."""
    mat = MaterialConfig(rho=rho, E=E, nu=nu)
    model = VUMATMaterialModel.from_deshpande_fleck(mat, ndim=ndim)
    model.props[:] = _make_df_props(E=E, nu=nu, **prop_kwargs)
    return model


def _step_single(model, straininc, dt, stress_old, state_old,
                 enerintern_old, enerinelas_old, density,
                 defgrad_new=None, stretch_new=None):
    """Advance a single quadrature point (nblock=1) by one increment dt."""
    return model.stress_and_state_update(
        straininc_voigt=straininc.reshape(1, 6),
        stressold_voigt=stress_old.reshape(1, 6),
        stateold=state_old.reshape(1, model.nstatev),
        enerinternold=np.array([enerintern_old], dtype=np.float64),
        enerinelasold=np.array([enerinelas_old], dtype=np.float64),
        density=np.array([density], dtype=np.float64),
        dt=dt,
        steptime=dt,
        totaltime=dt,
        defgradnew=defgrad_new,
        stretchnew=stretch_new,
    )


def test_vumat_df_shear_energy_and_readonly():
    """
    Verify shear energy accounting, read-only buffer safety, and zero-initialized accumulators.

    Method: Applies a purely elastic shear increment d_eps_12 = 1e-4 alongside non-trivial
    DEFGRADNEW and STRETCHNEW arrays on a single Gauss point.
    Passing criteria:
      1. stress_new[0, 3] == 2*G*d_eps_12 and e_int_new[0] == (sigma_12 * d_eps_12) / rho (rtol=1e-12),
         with zero inelastic dissipation (e_inel_new[0] == 0.0).
      2. DEFGRADNEW and STRETCHNEW remain bit-for-bit identical to their input values.
      3. STATEV(22) (SOT_DDP_SOT) and STATEV(23) (ITER_USED) equal 0.0 on an elastic step.
    """
    # --- 1. Configure high-yield elastic test point and input buffers ---
    rho, E, nu = 270.0, 300.0e6, 0.25
    model = _make_df_model(rho=rho, E=E, nu=nu, var_a=10.0e6, ndim=3)

    d_eps_12 = 1.0e-4  # purely elastic shear
    straininc = np.array([0.0, 0.0, 0.0, d_eps_12, 0.0, 0.0], dtype=np.float64)
    defgrad_in = np.array([[1.0, 1.0, 1.0, 0.05, 0.0, 0.0, 0.02, 0.0, 0.0]], dtype=np.float64)
    defgrad_ref = defgrad_in.copy()
    stretch_in = np.array([[1.0, 1.0, 1.0, 0.01, 0.0, 0.0]], dtype=np.float64)
    stretch_ref = stretch_in.copy()

    # --- 2. Execute single VUMAT increment ---
    stress_new, state_new, e_int_new, e_inel_new = _step_single(
        model, straininc, dt=1.0e-6,
        stress_old=np.zeros(6), state_old=np.zeros(model.nstatev),
        enerintern_old=0.0, enerinelas_old=0.0, density=rho,
        defgrad_new=defgrad_in, stretch_new=stretch_in,
    )

    # --- 3. Passing criteria: exact shear energy, immutable inputs, clean accumulators ---
    two_g = E / (1.0 + nu)
    expected_s12 = two_g * d_eps_12
    expected_e_int = (expected_s12 * d_eps_12) / rho
    assert np.isclose(stress_new[0, 3], expected_s12, rtol=1e-12)
    assert np.isclose(e_int_new[0], expected_e_int, rtol=1e-12)
    assert e_inel_new[0] == 0.0

    np.testing.assert_array_equal(defgrad_in, defgrad_ref)
    np.testing.assert_array_equal(stretch_in, stretch_ref)

    assert state_new[0, 21] == 0.0
    assert state_new[0, 22] == 0.0


def test_vumat_df_yield_surface_alpha_coupling():
    """
    Verify Deshpande-Fleck yield surface aspect ratio p_y / tau_y = sqrt(3) / alpha.

    Method: Evaluates analytical hydrostatic yield pressure p_y = Y0 / (alpha * sqrt(A8))
    and pure-shear yield stress tau_y = Y0 / sqrt(3 * A8), bracketing each threshold with
    elastic (0.999x) and plastic (1.001x) trial strain increments.
    Passing criteria: Plastic multiplier DG == 0.0 at 0.999x yield and DG > 0.0 at 1.001x yield
    for both pure hydrostatic compression and pure shear.
    """
    # --- 1. Compute analytical hydrostatic and shear yield thresholds ---
    rho, E, nu, alpha, Y0 = 270.0, 300.0e6, 0.25, 2.12, 2.5e6
    model = _make_df_model(rho=rho, E=E, nu=nu, alpha=alpha, beta=alpha, var_a=Y0, var_p=1.5)
    
    A8 = 1.0 / (1.0 + alpha**2 / 9.0)
    p_y = Y0 / (alpha * np.sqrt(A8))
    tau_y = Y0 / np.sqrt(3.0 * A8)
    K_bulk = E / (3.0 * (1.0 - 2.0 * nu))
    two_g = E / (1.0 + nu)

    # --- 2. Bracket pure hydrostatic yield threshold (0.999 vs 1.001) ---
    for factor, expect_plastic in [(0.999, False), (1.001, True)]:
        eps_v = -factor * p_y / (3.0 * K_bulk)
        s_inc = np.array([eps_v, eps_v, eps_v, 0.0, 0.0, 0.0])
        _, st, _, _ = _step_single(
            model, s_inc, dt=1.0e-5, stress_old=np.zeros(6),
            state_old=np.zeros(model.nstatev), enerintern_old=0.0,
            enerinelas_old=0.0, density=rho,
        )
        assert bool(st[0, 2] > 0.0) is expect_plastic

    # --- 3. Bracket pure shear yield threshold (0.999 vs 1.001) ---
    for factor, expect_plastic in [(0.999, False), (1.001, True)]:
        eps_12 = factor * tau_y / two_g
        s_inc = np.array([0.0, 0.0, 0.0, eps_12, 0.0, 0.0])
        _, st, _, _ = _step_single(
            model, s_inc, dt=1.0e-5, stress_old=np.zeros(6),
            state_old=np.zeros(model.nstatev), enerintern_old=0.0,
            enerinelas_old=0.0, density=rho,
        )
        assert bool(st[0, 2] > 0.0) is expect_plastic


def test_vumat_df_peric_rate_sensitivity():
    """
    Verify Peric viscoplastic overstress rate sensitivity in vumat_df.f.

    Method: Drives 20 uniaxial compressive strain increments (d_eps_11 = -0.005) under
    quasi-static (dt = 0.1 s) and high-rate (dt = 1 us) time steps with mu=1e-3, eta=0.25.
    Passing criteria: Dynamic axial compressive stress magnitude |s_dyn[0]| strictly exceeds
    quasi-static |s_qs[0]|, and Newton-Raphson converges in 1..49 iterations for both rates.
    """
    # --- 1. Configure rate-sensitive foam model (mu=1e-3, eta=0.25) ---
    rho, E, nu, mu, eta = 270.0, 300.0e6, 0.25, 1.0e-3, 0.25
    model = _make_df_model(rho=rho, E=E, nu=nu, mu=mu, eta=eta)

    def run_rate(dt):
        stress = np.zeros(6)
        state = np.zeros(model.nstatev)
        e_int, e_inel = 0.0, 0.0
        s_inc = np.array([-0.005, 0.0, 0.0, 0.0, 0.0, 0.0])
        for _ in range(20):
            stress_a, state_a, e_int_a, e_inel_a = _step_single(
                model, s_inc, dt=dt, stress_old=stress, state_old=state,
                enerintern_old=e_int, enerinelas_old=e_inel, density=rho,
            )
            stress, state = stress_a[0], state_a[0]
            e_int, e_inel = float(e_int_a[0]), float(e_inel_a[0])
        return stress.copy(), state.copy()

    # --- 2. Run quasi-static vs. dynamic loading paths ---
    s_qs, st_qs = run_rate(dt=1.0e-1)
    s_dyn, st_dyn = run_rate(dt=1.0e-6)

    # --- 3. Passing criteria: positive rate strengthening and fast Newton convergence ---
    assert abs(s_dyn[0]) > abs(s_qs[0])
    assert 0 < st_qs[22] < 50
    assert 0 < st_dyn[22] < 50


def test_vumat_df_deep_densification_convergence():
    """
    Verify Newton-Raphson convergence and state monotonicity during deep foam densification.

    Method: Drives a 3D Gauss point to 70% nominal compaction (lambda = 0.30, true logarithmic
    strain ln(0.30) over 241 uniform increments at dt = 1 us) deep into the compaction regime.
    Passing criteria: All stress and STATEV entries remain finite at every step, equivalent
    plastic strain STATEV(4) increases monotonically past 0.9, axial stress remains compressive
    (stress[0] < 0), and Newton iterations STATEV(23) remain strictly below 100 on all steps.
    """
    
    # --- 1. Initialize 3D Gauss point and compaction trajectory ---
    rho, E, nu = 270.0, 300.0e6, 0.25
    model = _make_df_model(rho=rho, E=E, nu=nu)

    stress = np.zeros(6)
    state = np.zeros(model.nstatev)
    e_int, e_inel = 0.0, 0.0
    n_steps = 241  # sum(d_eps_11) = ln(0.30) -> lambda = 0.30 (true 70% nominal compaction)
    d_eps_11 = np.log(0.30) / n_steps
    s_inc = np.array([d_eps_11, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    prev_eq_plas = 0.0
    for _ in range(n_steps):
        stress_a, state_a, e_int_a, e_inel_a = _step_single(
            model, s_inc, dt=1.0e-6, stress_old=stress, state_old=state,
            enerintern_old=e_int, enerinelas_old=e_inel, density=rho,
        )
        stress, state = stress_a[0], state_a[0]
        e_int, e_inel = float(e_int_a[0]), float(e_inel_a[0])

        assert np.all(np.isfinite(stress))
        assert np.all(np.isfinite(state))
        assert state[3] >= prev_eq_plas
        assert state[22] < 100
        prev_eq_plas = state[3]

    assert np.isclose(np.exp(n_steps * d_eps_11), 0.30, rtol=1e-14)
    assert prev_eq_plas > 0.9
    assert stress[0] < 0.0