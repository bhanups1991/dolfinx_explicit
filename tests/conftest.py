"""
Shared pytest fixtures for the dolfinx_explicit verification suite.

Provides standardized baseline material configurations (such as the closed-cell
aluminum foam model used across 2D/3D single-element and end-to-end smoke tests)
so that constitutive and kinematic tests share consistent, reproducible parameters.
"""

import pytest

import sys

from src.preprocessing.config import MaterialConfig


@pytest.fixture
def foam_material() -> MaterialConfig:
    """
    Baseline aluminum-foam MaterialConfig for Deshpande-Fleck / Peric tests.

    Provides isotropic elastic constants, yield-surface shape factors (alfa, beta),
    Peric viscoplastic rate parameters (rate_mu, rate_eta), and exponential-logarithmic
    compaction hardening coefficients (var_a through var_p) for 2D/3D element and
    solver smoke verification.
    """
    return MaterialConfig(
        # --- Density and isotropic elastic constants ---
        rho=500.0,
        E=1.0e9,
        nu=0.25,
        # --- Deshpande-Fleck yield surface shape parameters ---
        plas_pr=0.0,
        alfa=2.12,
        beta=1.0,
        # --- Peric viscoplastic overstress rate parameters ---
        rate_mu=1.0e-4,
        rate_eta=1.0,
        # --- Isotropic compaction hardening curve parameters ---
        var_a=3.444e6,
        var_b=0.511e6,
        var_d=0.05,
        var_e=20.0,
        var_p=1.5,
        c0=10.0e6,
    )