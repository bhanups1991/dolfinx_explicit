"""
Unit tests for 2D finite-strain kinematic kernels in src/solvers/kinematics.py.

Tests conducted:
  1. test_polar_decomposition_exact      -- Exact recovery of orthogonal R, symmetric stretch U, and J.
  2. test_objectivity_large_rigid_rotation -- Zero co-rotational strain increment under 75 deg rotation.
  3. test_pk1_uniaxial_compression       -- Exact PK1 stress pull-back P = J * sigma * F^(-T) at 60% strain.
"""

import numpy as np
from src.solvers.kinematics import (
    polar_decomposition_2d,
    corotational_strain_increment_2d,
    corotational_to_pk1_2d,
)


def _rot2d(theta: float) -> np.ndarray:
    """Return flattened 2x2 proper orthogonal rotation matrix [cos, -sin, sin, cos]."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c, -s, s, c], dtype=np.float64)


def test_polar_decomposition_exact():
    """
    Verify exact 2D right polar decomposition F = R * U.

    Method: Synthesizes F = R(1.1 rad) * U from an analytical rotation R_true and symmetric
    positive-definite stretch U_true, then decomposes F via polar_decomposition_2d.
    Passing criteria: R == R_true, U == U_true, and J == det(F) within atol=1e-14.
    """
    theta = 1.1  # ~63 deg
    R_true = _rot2d(theta).reshape(2, 2)
    U_true = np.array([[0.4, 0.15], [0.15, 1.2]], dtype=np.float64)
    F = (R_true @ U_true).reshape(1, 4)

    R, U, J = polar_decomposition_2d(F)
    assert np.allclose(R.reshape(2, 2), R_true, atol=1e-14)
    assert np.allclose(U.reshape(2, 2), U_true, atol=1e-14)
    assert np.isclose(J[0], np.linalg.det(F.reshape(2, 2)), atol=1e-14)


def test_objectivity_large_rigid_rotation():
    """
    Verify Gate 1a incremental objectivity under a superposed 75 deg rigid rotation.

    Method: Applies a pure rigid rotation Q(75 deg) to an already deformed state
    F_new = Q * F_old and computes the Green-Naghdi co-rotational strain increment.
    Passing criteria: All components of deps vanish within atol=1e-14.
    """
    F_old = np.array([[0.6, 0.2, 0.1, 1.1]], dtype=np.float64)
    Q = _rot2d(np.deg2rad(75.0)).reshape(2, 2)
    F_new = (Q @ F_old.reshape(2, 2)).reshape(1, 4)

    deps = corotational_strain_increment_2d(F_old, F_new)
    assert np.allclose(deps, 0.0, atol=1e-14)


def test_pk1_uniaxial_compression():
    """
    Verify exact 2D First Piola-Kirchhoff stress pull-back P = J * sigma * F^(-T).

    Method: Evaluates corotational_to_pk1_2d for 60% uniaxial compression (F_11 = 0.4,
    F_22 = 1.0, J = 0.4) under a known diagonal co-rotational stress state.
    Passing criteria: P_11 == sig_11 and P_22 == 0.4 * sig_22 within rtol=1e-14,
    with zero off-diagonal shear components (atol=1e-14).
    """
    F_new = np.array([[0.4, 0.0, 0.0, 1.0]], dtype=np.float64)
    R_new, _, J_new = polar_decomposition_2d(F_new)
    stress_hat = np.array([[-10.0e6, -2.0e6, -2.0e6, 0.0, 0.0, 0.0]])

    P, sig = corotational_to_pk1_2d(stress_hat, F_new, R_new, J_new)
    # P11 = J * sig11 / F11 = sig11, P22 = J * sig22 / F22 = 0.4 * sig22
    assert np.isclose(P[0, 0], -10.0e6, rtol=1e-14)
    assert np.isclose(P[0, 3], -0.8e6, rtol=1e-14)
    assert np.isclose(P[0, 1], 0.0, atol=1e-14)
    assert np.isclose(P[0, 2], 0.0, atol=1e-14)