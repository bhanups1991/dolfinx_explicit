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
    good_mat = _elastic_material()

    invalid_cases = [
        (MaterialConfig(rho=-100.0, E=70.0e9, nu=0.33), np.ones(8, dtype=np.float64)),
        (MaterialConfig(rho=2700.0, E=0.0, nu=0.33), np.ones(8, dtype=np.float64)),
        (MaterialConfig(rho=2700.0, E=70.0e9, nu=0.5), np.ones(8, dtype=np.float64)),
        (good_mat, np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64)),
    ]
    for mat_bad, mass_bad in invalid_cases:
        with pytest.raises(ValueError):
            run_preflight_checks(
                domain=domain,
                material=mat_bad,
                f_bar=True,
                bulk_viscosity=False,
                nlgeom=False,
                dt_init=2.0e-4,
                dt_crit_est=1.0e-4,
                lumped_mass=mass_bad,
                comm=MPI.COMM_WORLD,
            )

    # Valid parameters with Tet4 + f_bar=True, nlgeom=False, and dt_init > dt_crit_est emit warnings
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
        assert "Tet4" in captured.out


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

    with pytest.raises(SolverInstabilityError, match="Runaway energy drift"):
        check_runtime_instability(
            step=5,
            t=2.0e-6,
            ke=20.0,
            ie=10.0,
            initial_energy=10.0,
            ext_work=0.0,
            drift_limit=0.25,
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
    Verify end-to-end 3D Hex8 Jaumann objectivity on an anisotropic pre-strained state
    rotated through 180 deg: sigma(theta) = R(theta) * sigma_0 * R(theta)^T and
    f_int(theta) = R(theta) * f_int(0), with orthogonal spin frame Q^T Q = I.
    """
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    mat = _elastic_material()
    model = VUMATMaterialModel.from_johnson_cook(
        mat, E=mat.E, nu=mat.nu, A=1.0e12, B=0.0, n=1.0, C=0.0, ndim=3
    )
    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    asm = ExplicitForceAssembler(
        domain, facet_tags, fields, model, mat,
        f_bar=False, bulk_viscosity=False, stress_rate="jaumann",
    )
    asm.build_cached_forms(u)

    state = {
        "stress": np.zeros((1, asm.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((1, asm.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((1, asm.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((1, asm.n_qp), dtype=np.float64),
        "density": np.full((1, asm.n_qp), mat.rho, dtype=np.float64),
    }

    # --- 1. Apply anisotropic elastic uniaxial pre-strain ---
    dt = 1.0e-6
    eps0 = 1.0e-4
    F0 = np.diag([1.0 + eps0, 1.0, 1.0])
    coords = fields.V.tabulate_dof_coordinates()
    u_vals = coords @ (F0 - np.eye(3)).T
    u.x.array[:] = u_vals.reshape(-1)
    u.x.scatter_forward()

    asm.update_stress_with_vumat(dt=dt, constitutive_state=state, steptime=dt, totaltime=dt)
    sig0 = asm.sigma_dg.x.array[:9].reshape(3, 3).copy()
    f0 = asm.assemble_internal_force().array.reshape(-1, 3).copy()
    assert abs(sig0[0, 0] - sig0[1, 1]) > 1.0e5

    # --- 2. Superimpose incremental rigid-body rotations through 180 deg ---
    for idx, deg in enumerate(range(15, 181, 15), start=2):
        R = _rot_z_3d(np.deg2rad(float(deg)))
        A = R @ F0 - np.eye(3)
        u.x.array[:] = (coords @ A.T).reshape(-1)
        u.x.scatter_forward()

        asm.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=idx * dt, totaltime=idx * dt
        )
        Q = asm._jaumann_Q[0, 0]
        assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-12)
        assert np.allclose(Q, R, atol=1e-12)

        sig_num = asm.sigma_dg.x.array[:9].reshape(3, 3)
        sig_exact = R @ sig0 @ R.T
        assert np.allclose(sig_num, sig_exact, rtol=1e-12, atol=1.0e-12 * mat.E)

        f_num = asm.assemble_internal_force().array.reshape(-1, 3)
        assert np.allclose(f_num, f0 @ R.T, rtol=1e-12, atol=1.0e-12 * mat.E)


def test_explicit_driver_jaumann_stress_rate_wiring():
    """Verify ExplicitDynamicsSolver exercises Jaumann spin rotation with a rate-form VUMAT."""
    domain = mesh.create_box(
        MPI.COMM_WORLD, [[0.0, 0.0, 0.0], [0.04, 0.01, 0.01]], [2, 1, 1],
        cell_type=mesh.CellType.hexahedron,
    )
    mat = _elastic_material()
    model = VUMATMaterialModel.from_johnson_cook(
        mat, E=mat.E, nu=mat.nu, A=1.0e12, B=0.0, n=1.0, C=0.0, ndim=3
    )

    dirichlet_bcs = [
        (0, lambda c: np.isclose(c[:, 0], 0.0)),
        (1, lambda c: np.isclose(c[:, 0], 0.0)),
    ]
    # Combined axial + shear initial velocity generates non-zero deformation AND spin W != 0
    v0 = lambda c: np.column_stack(
        (10.0 * np.sin(np.pi * c[:, 0] / 0.04), 5.0 * (c[:, 0] / 0.04), np.zeros(len(c)))
    )

    solver = ExplicitDynamicsSolver(
        domain=domain, material=mat, constitutive_model=model,
        nlgeom=True, f_bar=False, bulk_viscosity=False, stress_rate="jaumann",
        dirichlet_bcs=dirichlet_bcs, v0=v0,
    )
    assert solver.assembler.stress_rate == "jaumann"

    u_out, history = solver.run(t_end=5.0e-7, dt=1.0e-7, sample_every=1)
    assert len(history) == 5
    assert np.all(np.isfinite(u_out.x.array))
    assert np.max(np.abs(u_out.x.array)) > 0.0
    assert history[-1]["IE"] > 0.0
    assert max(h["err"] for h in history) < 1e-3

    # Verify non-trivial, orthogonal spin frame Q was accumulated
    Q = solver.assembler._jaumann_Q
    assert Q is not None
    assert np.max(np.abs(Q - np.eye(3))) > 0.0
    assert np.allclose(np.einsum("...ji,...jk->...ik", Q, Q), np.eye(3), atol=1e-12)


def test_element_inversion_abort_on_nonpositive_jacobian():
    """Verify J <= 0 triggers ElementInversionError with exact cell index and coordinates."""
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)

    for bad_val in (-0.05, 0.0):
        with pytest.raises(ElementInversionError):
            check_jacobian_validity(
                np.array([[bad_val]], dtype=np.float64),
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

    # End-to-end 2-cell Hex8 check: invert ONLY local cell 1 and verify reported cell & centroid
    dom2 = mesh.create_box(
        MPI.COMM_WORLD, [[0.0, 0.0, 0.0], [2.0, 1.0, 1.0]], [2, 1, 1],
        cell_type=mesh.CellType.hexahedron,
    )
    fdim = dom2.topology.dim - 1
    dom2.topology.create_connectivity(fdim, dom2.topology.dim)
    ftags = mesh.meshtags(dom2, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))
    mat = _elastic_material()
    model = VUMATMaterialModel.from_johnson_cook(
        mat, E=mat.E, nu=mat.nu, A=1.0e12, B=0.0, n=1.0, C=0.0, ndim=3
    )
    fields = FieldBuilder(dom2, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V)
    asm = ExplicitForceAssembler(dom2, ftags, fields, model, mat, f_bar=False, bulk_viscosity=False)
    asm.build_cached_forms(u)

    gdofs_c1 = np.asarray(dom2.geometry.dofmap[1], dtype=np.int32).ravel()
    c1_ref = dom2.geometry.x[gdofs_c1, :3].mean(axis=0)
    coords = fields.V.tabulate_dof_coordinates()
    u_vals = np.zeros_like(coords)
    if c1_ref[0] > 1.0:
        u_vals[np.isclose(coords[:, 0], 2.0), 0] = -1.5
    else:
        u_vals[np.isclose(coords[:, 0], 0.0), 0] = 1.5
    u.x.array[:] = u_vals.reshape(-1)
    u.x.scatter_forward()

    st = {
        "stress": np.zeros((2, asm.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((2, asm.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((2, asm.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((2, asm.n_qp), dtype=np.float64),
        "density": np.full((2, asm.n_qp), mat.rho, dtype=np.float64),
    }
    with pytest.raises(ElementInversionError) as exc_info:
        asm.update_stress_with_vumat(dt=1.0e-6, constitutive_state=st, steptime=1.0e-6, totaltime=1.0e-6)
    msg = str(exc_info.value)
    assert "cell=1" in msg
    assert f"{c1_ref[0]:.3e}" in msg


def test_characteristic_lengths_anisotropic_hex8_and_tet4():
    """
    Verify geometry-safe L_e is smaller than cell_diameter / sqrt(3) on elongated
    Hex8 (AR = 8) and Tet4 meshes.
    """
    # Elongated 3D Hex8 box: [0, 8] x [0, 1] x [0, 1] -> through-thickness L_e ~ 1.0, diagonal ~ sqrt(66)
    domain_hex = mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0, 0.0]), np.array([8.0, 1.0, 1.0])],
        [1, 1, 1],
        cell_type=mesh.CellType.hexahedron,
    )
    L_e_hex, max_ar_hex = compute_characteristic_lengths(domain_hex)
    assert np.isclose(max_ar_hex, 8.0, rtol=1e-12)
    assert np.allclose(L_e_hex, 1.0, rtol=1e-12)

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

    # Elongated 2D Quad4 and Tri3 rectangles: [0, 8] x [0, 1]
    domain_quad = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([8.0, 1.0])],
        [1, 1],
        cell_type=mesh.CellType.quadrilateral,
    )
    L_e_quad, max_ar_quad = compute_characteristic_lengths(domain_quad)
    assert np.allclose(L_e_quad, 1.0, rtol=1e-12)
    assert np.isclose(max_ar_quad, 8.0, rtol=1e-12)

    domain_tri = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([8.0, 1.0])],
        [1, 1],
        cell_type=mesh.CellType.triangle,
    )
    L_e_tri, max_ar_tri = compute_characteristic_lengths(domain_tri)
    e_hyp = np.hypot(8.0, 1.0)
    expected_tri_le = min(2.0 * 4.0 / e_hyp, 4.0 * 4.0 / (8.0 + 1.0 + e_hyp))
    assert np.allclose(L_e_tri, expected_tri_le, rtol=1e-12)
    assert np.isclose(max_ar_tri, 8.0 / expected_tri_le, rtol=1e-12)
    
    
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
    """Verify non-trivial Jaumann dynamics match across 1 and 2 MPI ranks."""
    results = []
    for nprocs in (1, 2):
        script = (
            "import json, numpy as np; from mpi4py import MPI; from dolfinx import mesh; "
            "from src.preprocessing.config import MaterialConfig; "
            "from src.materials.vumat_material import VUMATMaterialModel; "
            "from src.solvers.explicit_driver import ExplicitDynamicsSolver; "
            "dom = mesh.create_box(MPI.COMM_WORLD, [[0,0,0],[0.04,0.01,0.01]], [4,2,2], "
            "cell_type=mesh.CellType.hexahedron); "
            "mat = MaterialConfig(rho=2700.0, E=70.0e9, nu=0.33); "
            "mod = VUMATMaterialModel.from_johnson_cook(mat, E=mat.E, nu=mat.nu, A=1.0e12, B=0.0, n=1.0, C=0.0, ndim=3); "
            "bcs = [(0, lambda c: np.isclose(c[:,0], 0.0)), (1, lambda c: np.isclose(c[:,0], 0.0))]; "
            "v0 = lambda c: np.column_stack((10.0*np.sin(np.pi*c[:,0]/0.04), 5.0*(c[:,0]/0.04), np.zeros(len(c)))); "
            "drv = ExplicitDynamicsSolver(dom, mat, mod, nlgeom=True, f_bar=False, "
            "bulk_viscosity=True, stress_rate='jaumann', dirichlet_bcs=bcs, v0=v0); "
            "u, hist = drv.run(t_end=5.0e-6, cfl=0.3, sample_every=1); "
            "u_sq = MPI.COMM_WORLD.allreduce(float(np.dot(u.x.array[:drv.n_own], u.x.array[:drv.n_own])), op=MPI.SUM); "
            "MPI.COMM_WORLD.rank == 0 and print(json.dumps({"
            "'u_l2': float(np.sqrt(u_sq)), 'ke': hist[-1]['KE'], 'ie': hist[-1]['IE'], 'steps': len(hist)}))"
        )
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = f"{PROJECT_ROOT}:{PROJECT_ROOT / 'src'}:" + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            ["mpirun", "-n", str(nprocs), sys.executable, "-c", script],
            capture_output=True, text=True, env=env, timeout=30,
        )
        assert proc.returncode == 0, f"mpirun failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        results.append(__import__("json").loads(proc.stdout.strip().splitlines()[-1]))

    r1, r2 = results
    assert r1["steps"] == r2["steps"] and r1["steps"] > 5
    assert r1["u_l2"] > 0.0 and r1["ie"] > 0.0
    for key in ("u_l2", "ke", "ie"):
        assert np.isclose(r1[key], r2[key], rtol=1e-10, atol=0.0)