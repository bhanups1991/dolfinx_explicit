import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from materials.vumat_material import VUMATMaterialError, VUMATMaterialModel, check_vumat_outputs_finite
from preprocessing.config import MaterialConfig
from preprocessing.constants import PROXIMALEND
from preprocessing.fem_fields import FieldBuilder
from solvers.explicit_driver import (
    ExplicitDynamicsSolver,
    SolverInstabilityError,
    check_runtime_instability,
    run_preflight_checks,
)
from solvers.explicit_forces import ExplicitForceAssembler, compute_characteristic_lengths
from solvers.kinematics import (
    ElementInversionError,
    apply_f_bar,
    check_jacobian_validity,
    corotate_strain_and_stress,
    jaumann_step_rotation,
    push_forward_stress,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _elastic_material() -> MaterialConfig:
    return MaterialConfig(rho=2700.0, E=70.0e9, nu=0.33)


def _rot_z_3d(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

def test_preflight_checks_errors_and_warnings(capsys):
    """Verify pre-flight catches invalid material/mass values and emits rank-0 warnings."""
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.tetrahedron)
    bad_rho = MaterialConfig(rho=-100.0, E=70.0e9, nu=0.33)

    with pytest.raises(ValueError):
        run_preflight_checks(
            domain=domain,
            material=bad_rho,
            f_bar=True,
            bulk_viscosity=False,
            nlgeom=False,
            dt_init=2.0e-4,
            dt_crit_est=1.0e-4,
            lumped_mass=np.ones(8, dtype=np.float64),
            comm=MPI.COMM_WORLD,
        )

    # Valid parameters with Tet4 + f_bar=True, nlgeom=False, and dt_init > dt_crit_est emit warnings
    good_mat = _elastic_material()
    run_preflight_checks(
        domain=domain,
        material=good_mat,
        f_bar=True,
        bulk_viscosity=False,
        nlgeom=False,
        dt_init=2.0e-4,
        dt_crit_est=1.0e-4,
        lumped_mass=np.ones(8, dtype=np.float64),
        comm=MPI.COMM_WORLD,
    )
    captured = capsys.readouterr()
    if MPI.COMM_WORLD.rank == 0:
        assert "[WARN][preflight]" in captured.out


def test_runtime_instability_and_vumat_output_checks(capsys):
    """Verify NaN/Inf stress/state and severe lambda_min warnings are caught."""
    with pytest.raises(VUMATMaterialError):
        check_vumat_outputs_finite(np.array([[np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]]), None, step=3, t=1.0e-6)

    with pytest.raises(SolverInstabilityError):
        check_runtime_instability(
            step=5,
            t=2.0e-6,
            ke=np.nan,
            ie=10.0,
            comm=MPI.COMM_WORLD,
        )

    # Severe compression warning when lambda_min < 0.25
    check_runtime_instability(
        step=6,
        t=2.5e-6,
        ke=10.0,
        ie=5.0,
        ext_work=15.0,
        lambda_min=0.15,
        comm=MPI.COMM_WORLD,
    )
    captured = capsys.readouterr()
    if MPI.COMM_WORLD.rank == 0:
        assert "[WARN][driver]" in captured.out


def test_jaumann_rigid_body_rotation_objectivity():
    """
    Verify Jaumann incremental rotation stays orthogonal, converges to exact rotation
    under incremental stepping, and produces zero corotated strain increment when D = 0.
    """
    total_angle = np.deg2rad(37.5)
    R_target = _rot_z_3d(total_angle)

    n_substeps = 200
    d_angle = total_angle / n_substeps
    dW_inc = np.array(
        [
            [0.0, -d_angle, 0.0],
            [d_angle, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )[None, None, :, :]

    Q = np.broadcast_to(np.eye(3, dtype=np.float64), (1, 1, 3, 3)).copy()
    for _ in range(n_substeps):
        _, Q = jaumann_step_rotation(dW_inc, Q)

    assert np.allclose(Q[0, 0].T @ Q[0, 0], np.eye(3), atol=1e-12)
    assert np.allclose(Q[0, 0], R_target, atol=1e-6)

    # Zero spatial strain increment under rigid rotation -> zero corotated strain increment
    dD_zero = np.zeros((1, 1, 3, 3), dtype=np.float64)
    d_eps_hat, active_frame = corotate_strain_and_stress(
        "jaumann",
        dD_zero,
        dt=1.0,
        Q_curr=Q,
        Q_mid=Q,
    )
    assert np.allclose(d_eps_hat, 0.0, atol=1e-14)

    # Isotropic stress stays invariant under frame rotation (scaled for 125 MPa magnitude)
    p_val = 125.0e6
    sigma_corot = np.diag([p_val, p_val, p_val])[None, None, :, :]
    sigma_spatial = push_forward_stress(sigma_corot, active_frame)
    assert np.allclose(sigma_spatial, sigma_corot, rtol=1e-11, atol=1e-5)


def test_explicit_driver_jaumann_stress_rate_wiring():
    """Verify ExplicitDynamicsSolver accepts stress_rate='jaumann' and runs cleanly."""
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    mat = _elastic_material()
    model = VUMATMaterialModel.from_neo_hookean(mat, E=mat.E, nu=mat.nu, ndim=3)

    solver = ExplicitDynamicsSolver(
        domain=domain,
        material=mat,
        constitutive_model=model,
        nlgeom=True,
        f_bar=False,
        bulk_viscosity=True,
        stress_rate="jaumann",
    )
    assert solver.assembler.stress_rate == "jaumann"

    u_out, history = solver.run(t_end=3.0e-9, dt=1.0e-9, sample_every=1)
    assert len(history) == 3
    assert np.all(np.isfinite(u_out.x.array))


def test_element_inversion_abort_on_nonpositive_jacobian():
    """Verify J <= 0 triggers ElementInversionError in check_jacobian_validity and apply_f_bar."""
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    det_bad = np.array([[-0.05]], dtype=np.float64)

    with pytest.raises(ElementInversionError):
        check_jacobian_validity(
            det_bad,
            domain=domain,
            step=12,
            t=1.5e-5,
            stage="test:J",
            comm=MPI.COMM_WORLD,
        )

    # Inverted F_flat (J < 0) passed to apply_f_bar must also raise ElementInversionError
    F_inv = np.broadcast_to(np.eye(3, dtype=np.float64).reshape(1, 1, 9), (1, 2, 9)).copy()
    F_inv[0, 1, 0] = -1.0  # det(F) = -1.0 < 0
    with pytest.raises(ElementInversionError):
        apply_f_bar(F_inv, dim=3, domain=domain, step=4, t=5.0e-6, comm=MPI.COMM_WORLD)


def test_characteristic_lengths_anisotropic_hex8_and_tet4():
    """
    Verify geometry-safe L_e is smaller than cell_diameter / sqrt(3) on elongated
    Hex8 (AR = 8) and Tet4 meshes, and flags high aspect ratio on rank 0.
    """
    # Elongated 3D Hex8 box: [0, 8] x [0, 1] x [0, 1] -> through-thickness L_e ~ 1.0, diagonal ~ sqrt(66)
    domain_hex = mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0, 0.0]), np.array([8.0, 1.0, 1.0])],
        [1, 1, 1],
        cell_type=mesh.CellType.hexahedron,
    )
    L_e_hex, max_ar_hex = compute_characteristic_lengths(domain_hex)
    assert max_ar_hex > 4.0

    if L_e_hex.size > 0:
        x_hex = domain_hex.geometry.x
        dofmap_hex = domain_hex.geometry.dofmap
        for c_idx in range(L_e_hex.size):
            pts = x_hex[dofmap_hex[c_idx], :3]
            # Longest pairwise vertex distance (cell diameter)
            diff = pts[:, None, :] - pts[None, :, :]
            cell_diam = float(np.max(np.linalg.norm(diff, axis=-1)))
            legacy_le = cell_diam / np.sqrt(3.0)
            assert L_e_hex[c_idx] < legacy_le

    # 3D Tet4 mesh on the same elongated box
    domain_tet = mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0, 0.0]), np.array([8.0, 1.0, 1.0])],
        [1, 1, 1],
        cell_type=mesh.CellType.tetrahedron,
    )
    L_e_tet, max_ar_tet = compute_characteristic_lengths(domain_tet)
    assert max_ar_tet > 4.0

    if L_e_tet.size > 0:
        x_tet = domain_tet.geometry.x
        dofmap_tet = domain_tet.geometry.dofmap
        for c_idx in range(L_e_tet.size):
            pts = x_tet[dofmap_tet[c_idx], :3]
            diff = pts[:, None, :] - pts[None, :, :]
            cell_diam = float(np.max(np.linalg.norm(diff, axis=-1)))
            legacy_le = cell_diam / np.sqrt(3.0)
            assert L_e_tet[c_idx] < legacy_le


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not available")
def test_jaumann_mpi_invariance_1_vs_2_ranks():
    """Verify Jaumann solver produces matching displacement norms across 1 and 2 MPI ranks."""
    results = []
    for nprocs in (1, 2):
        script = (
            "import json, numpy as np; from mpi4py import MPI; from dolfinx import mesh; "
            "from preprocessing.config import MaterialConfig; "
            "from materials.vumat_material import VUMATMaterialModel; "
            "from solvers.explicit_driver import ExplicitDynamicsSolver; "
            "dom = mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, cell_type=mesh.CellType.hexahedron); "
            "mat = MaterialConfig(rho=2700.0, E=70.0e9, nu=0.33); "
            "mod = VUMATMaterialModel.from_neo_hookean(mat, E=mat.E, nu=mat.nu, ndim=3); "
            "drv = ExplicitDynamicsSolver(dom, mat, mod, nlgeom=True, f_bar=False, "
            "bulk_viscosity=True, stress_rate='jaumann'); "
            "u, hist = drv.run(t_end=2.0e-7, cfl=0.3, sample_every=5); "
            "u_sq = MPI.COMM_WORLD.allreduce(float(np.dot(u.x.array[:drv.n_own], u.x.array[:drv.n_own])), op=MPI.SUM); "
            "MPI.COMM_WORLD.rank == 0 and print(json.dumps({'u_l2': float(np.sqrt(u_sq)), 'steps': len(hist)}))"
        )
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = f"{PROJECT_ROOT}:{PROJECT_ROOT / 'src'}:" + env.get("PYTHONPATH", "")
        proc = subprocess.run(
                    ["mpirun", "-n", str(nprocs), sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=30,
                )
        assert proc.returncode == 0, f"mpirun failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        results.append(__import__("json").loads(proc.stdout.strip().splitlines()[-1]))

    r1, r2 = results
    assert r1["steps"] == r2["steps"]
    assert np.isclose(r1["u_l2"], r2["u_l2"], rtol=1e-10, atol=1e-12)
