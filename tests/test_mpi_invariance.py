"""
MPI domain-decomposition invariance verification for parallel explicit simulations.

Tests conducted:
  1. test_mpi_vs_serial_invariance -- Confirms that partitioning a 3D finite-strain
     explicit simulation across 2 MPI ranks reproduces serial (1-rank) global energies
     and displacement norms to machine precision.
"""

import json
import shutil
import subprocess
import sys
import pytest
import numpy as np

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_mpi_case(nprocs: int) -> dict[str, float]:
    """Execute 60 steps of the 3D elastic bar benchmark under mpirun -n <nprocs>."""
    script = (
        "import json; from mpi4py import MPI; "
        "from tests.test_energy_conservation import run_3d_elastic_bar_explicit; "
        "ke0, ke, ie, pd, err, u_l2 = run_3d_elastic_bar_explicit(MPI.COMM_WORLD, n_steps=60); "
        "MPI.COMM_WORLD.rank == 0 and print(json.dumps({'ke0': ke0, 'ke': ke, 'ie': ie, 'u_l2': u_l2}))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{PROJECT_ROOT / 'src'}:" + env.get("PYTHONPATH", "")
    cmd = ["mpirun", "-n", str(nprocs), sys.executable, "-c", script]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"mpirun failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])

@pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not available")
def test_mpi_vs_serial_invariance():
    """
    Verify parallel MPI invariance between 1-rank and 2-rank execution.

    Method: Runs run_3d_elastic_bar_explicit(..., n_steps=60) via subprocess under
    mpirun -n 1 and mpirun -n 2, comparing MPI-reduced energies and displacement norm.
    Passing criteria: Strictly positive state (ke0, ke, ie, u_l2 > 0) and relative
    parity |X_serial - X_mpi2| / |X_serial| <= 1e-12 (rtol=1e-12, atol=0.0).
    """
    res_1 = _run_mpi_case(1)
    res_2 = _run_mpi_case(2)

    for key in ("ke0", "ke", "ie", "u_l2"):
        assert res_1[key] > 0.0, f"Expected non-zero {key}, got {res_1[key]}"
        assert np.isclose(res_1[key], res_2[key], rtol=1e-12, atol=0.0), (
            f"MPI mismatch on {key}: serial={res_1[key]}, mpi2={res_2[key]}"
        )