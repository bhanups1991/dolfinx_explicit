import numpy as np

from src.materials.vumat_wrapper import vumat_update_block

# Deshpande-Fleck / Peric foam parameters (matching explicit.py)
_DF_E = 71.4e6
_DF_NU = 0.18
_DF_RHO = 204.0
_DF_NSTATEV = 24
_DF_PROPS = np.array(
    [
        _DF_E, _DF_NU, 0.0, 2.12, 2.12,
        0.01, 0.001,
        3.444e6, 0.511e6, 0.05, 20.0, 1.5,
        8.668, -14.21, 13.3, -3.453, 3.602,
    ],
    dtype=np.float64,
)


def test_vumat_df_pure_shear_elastic():
    """Verify elastic shear stress and specific internal energy under pure tensorial shear."""
    gamma_xy = 1.0e-5
    strain_inc = np.zeros((1, 6), dtype=np.float64)
    strain_inc[0, 3] = gamma_xy  # tensorial shear strain

    stress_new, _, energy_new, _ = vumat_update_block(
        props=_DF_PROPS,
        straininc=strain_inc,
        stressold=np.zeros((1, 6), dtype=np.float64),
        stateold=np.zeros((1, _DF_NSTATEV), dtype=np.float64),
        enerinternold=np.zeros(1, dtype=np.float64),
        enerinelasold=np.zeros(1, dtype=np.float64),
        density=np.array([_DF_RHO], dtype=np.float64),
        dt=1.0e-8,
        cmname="AL_FOAM",
    )

    G = _DF_E / (2.0 * (1.0 + _DF_NU))
    tau_expected = 2.0 * G * gamma_xy
    energy_specific_expected = (2.0 * G * gamma_xy**2) / _DF_RHO

    assert np.isclose(stress_new[0, 3], tau_expected, rtol=1e-5)
    assert np.isclose(energy_new[0], energy_specific_expected, rtol=1e-5)


def test_vumat_df_openmp_chunking_invariance():
    """Verify nblock > 128 (OpenMP chunked path) matches nblock = 1 bit-for-bit for vumat_df."""
    nblock = 512
    deps = np.tile(np.array([-5e-3, 0.0, 0.0, 1e-3, 0.0, 0.0]), (nblock, 1))
    s_old = np.zeros((nblock, 6), dtype=np.float64)
    sdv_old = np.zeros((nblock, _DF_NSTATEV), dtype=np.float64)
    e_old = np.zeros(nblock, dtype=np.float64)
    rho = np.full(nblock, _DF_RHO, dtype=np.float64)

    s_chunked, sdv_chunked, ie_chunked, pd_chunked = vumat_update_block(
        props=_DF_PROPS, straininc=deps, stressold=s_old, stateold=sdv_old,
        enerinternold=e_old, enerinelasold=e_old, density=rho, dt=1e-6,
        cmname="AL_FOAM",
    )
    s_ref, sdv_ref, ie_ref, pd_ref = vumat_update_block(
        props=_DF_PROPS, straininc=deps[:1], stressold=s_old[:1], stateold=sdv_old[:1],
        enerinternold=e_old[:1], enerinelasold=e_old[:1], density=rho[:1], dt=1e-6,
        cmname="AL_FOAM",
    )

    assert np.allclose(s_chunked, s_ref[0], atol=0.0, rtol=0.0)
    assert np.allclose(sdv_chunked, sdv_ref[0], atol=0.0, rtol=0.0)
    assert np.allclose(ie_chunked, ie_ref[0], atol=0.0, rtol=0.0)
    assert np.allclose(pd_chunked, pd_ref[0], atol=0.0, rtol=0.0)