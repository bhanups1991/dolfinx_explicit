"""
End-to-end orchestration smoke tests for the ExplicitSimulation driver.

Tests conducted:
  1. test_explicit_simulation_end_to_end_smoke[False] -- Full setup() and run() pipeline
     in small-strain mode (NLGEOM=OFF).
  2. test_explicit_simulation_end_to_end_smoke[True]  -- Full setup() and run() pipeline
     in finite-strain mode (NLGEOM=ON).
"""

import numpy as np
import pytest

from src.preprocessing.config import (
    GeometryConfig,
    LoadConfig,
    OutputConfig,
    SolverConfig,
    TimeConfig,
)
from src.solvers.simulation_explicit import ExplicitSimulation


@pytest.mark.parametrize("finite_strain", [False, True])
def test_explicit_simulation_end_to_end_smoke(tmp_path, finite_strain, foam_material):
    """
    Verify end-to-end ExplicitSimulation.setup() and run() in small- and finite-strain modes.

    Method: Simulates a 50 mm x 10 mm plane-strain foam strip subjected to a 5 MPa
    half-sine pressure pulse over 20 us (dt_max = 1 us) with vumat_df.f.
    Passing criteria: All nodal displacements and quadrature stresses remain finite,
    wave propagation produces non-zero motion (max |u| > 0), and specific internal
    energy remains non-negative across all Gauss points.
    """
    # --- 1. Configure geometry, time-stepping, blast pulse, and solver mode ---
    geom = GeometryConfig(length=0.05, height=0.01, nx=5, ny=1, plane_strain=True)
    time_cfg = TimeConfig(t_end=2.0e-5, dt_maximum=1.0e-6, save_every=10)
    load_cfg = LoadConfig(
        pulse_type="half_sine",
        p_max=5.0e6,
        rise_time=1.0e-5,
        pulse_duration=2.0e-5,
        extra_params={},
    )
    output_cfg = OutputConfig(
        output_dir=str(tmp_path),
        save_fields=False,
        save_csv=False,
        plot_xt=False,
    )
    solver_cfg = SolverConfig(solvertype="explicit", finite_strain=finite_strain)

    # --- 2. Execute full simulation setup and time-marching loop ---
    sim = ExplicitSimulation(
        geometry=geom,
        material=foam_material,
        time_cfg=time_cfg,
        load_cfg=load_cfg,
        output_cfg=output_cfg,
        solver_cfg=solver_cfg,
    )
    sim.setup()
    sim.run()

    # --- 3. Passing criteria: finite fields, non-trivial motion, non-negative energy ---
    u_arr = sim.u.x.array
    assert np.all(np.isfinite(u_arr))
    assert np.max(np.abs(u_arr)) > 0.0
    assert np.all(np.isfinite(sim.constitutive_state["stress"]))
    assert np.all(sim.constitutive_state["enerintern"] >= 0.0)