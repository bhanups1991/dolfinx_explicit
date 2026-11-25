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
    """Smoke test for ExplicitSimulation.setup() and run() in small- and finite-strain modes."""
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

    u_arr = sim.u.x.array
    assert np.all(np.isfinite(u_arr))
    assert np.max(np.abs(u_arr)) > 0.0
    assert np.all(np.isfinite(sim.constitutive_state["stress"]))
    assert np.all(sim.constitutive_state["enerintern"] >= 0.0)