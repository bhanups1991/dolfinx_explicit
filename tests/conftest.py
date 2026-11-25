import pytest

from src.preprocessing.config import MaterialConfig


@pytest.fixture
def foam_material() -> MaterialConfig:
    """Shared aluminum-foam MaterialConfig for single-element and smoke tests."""
    return MaterialConfig(
        rho=500.0,
        E=1.0e9,
        nu=0.25,
        plas_pr=0.0,
        alfa=2.12,
        beta=1.0,
        rate_mu=1.0e-4,
        rate_eta=1.0,
        var_a=3.444e6,
        var_b=0.511e6,
        var_d=0.05,
        var_e=20.0,
        var_p=1.5,
        c0=10.0e6,
    )