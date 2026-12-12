"""
Verification tests for the Johnson-Cook viscoplastic metal VUMAT (vumat_jc.f).

Tests conducted:
  1. test_vumat_jc_3d_hex8_uniaxial_plasticity -- Verifies finite-strain 3D Hex8
     elastoplasticity for OFHC Copper (Johnson & Holmquist, 1988) against the analytical
     rate-dependent Johnson-Cook yield surface.
  2. test_openmp_chunking_invariance_jc        -- Verifies bit-for-bit determinism between
     multi-threaded OpenMP chunked execution (nblock=512 > 128) and serial execution (nblock=1).
"""

import os
import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

from src.preprocessing.fem_fields import FieldBuilder
from src.preprocessing.config import MaterialConfig
from src.materials.vumat_material import VUMATMaterialModel
from src.materials.vumat_wrapper import vumat_update_block
from src.solvers.explicit_forces import ExplicitForceAssembler


def test_vumat_jc_3d_hex8_uniaxial_plasticity():
    """
    Verify 3D Hex8 finite-strain Johnson-Cook plasticity against the analytical yield locus.

    Method: Drives a single 8-Gauss-point OFHC Copper hexahedral unit cube to 10%
    uniaxial compressive strain over 100 increments (dt = 1 us) coupled to vumat_jc.f,
    then compares the Cauchy von Mises stress against the Johnson-Cook flow stress.
    Passing criteria: Accumulated equivalent plastic strain ep_bar > 0.05 and von Mises
    stress q_vm matches (A + B * ep_bar^n) * (1 + C * ln(max(ep_dot/epsdot0, 1)))
    within rtol=1e-6.
    """
    # --- 1. Build 3D Hex8 unit cube and OFHC Copper Johnson-Cook model ---
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    # OFHC Copper (Johnson & Holmquist, 1988): rho = 8960 kg/m^3
    material = MaterialConfig(rho=8960.0, E=124.0e9, nu=0.34)
    model = VUMATMaterialModel.from_johnson_cook(material, ndim=3)

    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(domain, facet_tags, fields, model, material)
    assembler.build_cached_forms(u)

    state = {
        "stress": np.zeros((1, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((1, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "density": np.full((1, assembler.n_qp), material.rho, dtype=np.float64),
    }

    # --- 2. Drive 10% uniaxial compression in 100 steps (well into plasticity) ---
    n_steps = 100
    dt = 1e-6
    coords = fields.V.tabulate_dof_coordinates()
    for step in range(1, n_steps + 1):
        eps_x = -0.10 * (step / n_steps)
        u_vals = np.zeros((coords.shape[0], 3), dtype=np.float64)
        u_vals[:, 0] = eps_x * coords[:, 0]
        u.x.array[:] = u_vals.reshape(-1)
        u.x.scatter_forward()

        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=step * dt, totaltime=step * dt
        )

    # --- 3. Passing criteria: von Mises stress matches Johnson-Cook yield surface at all 8 QPs ---
    s = state["stress"][0]  # shape (8, 6)
    p = np.sum(s[:, :3], axis=1) / 3.0
    d = np.column_stack((s[:, 0] - p, s[:, 1] - p, s[:, 2] - p, s[:, 3], s[:, 4], s[:, 5]))
    q_vm = np.sqrt(1.5 * (np.sum(d[:, :3] ** 2, axis=1) + 2.0 * np.sum(d[:, 3:] ** 2, axis=1)))

    ep_bar = state["statev"][0, :, 0]
    ep_dot = state["statev"][0, :, 1]
    A, B, n, C, epsdot0 = 90.0e6, 292.0e6, 0.31, 0.025, 1.0
    sy_expected = (A + B * (ep_bar ** n)) * (1.0 + C * np.log(np.maximum(ep_dot / epsdot0, 1.0)))

    assert np.all(ep_bar > 0.05)
    assert np.allclose(q_vm, sy_expected, rtol=1e-6)

def test_openmp_chunking_invariance_jc():
    """
    Verify OpenMP chunking invariance (nblock=512 > 128 vs. serial nblock=1) for vumat_jc.f.

    Method: Evaluates 512 distinct quadrature points spanning both elastic and plastic
    states in parallel OpenMP chunks via vumat_pywrap.f90, comparing every point against
    an independent single-point (nblock=1) call.
    Passing criteria: Non-trivial mixed elastic/plastic response and bit-for-bit parity
    (atol=0.0, rtol=0.0) across Cauchy stress, state variables (STATEV), specific internal
    energy, and specific inelastic energy.
    """
    # --- 1. Prepare 512 distinct quadrature points spanning elastic and plastic states ---
    lib_jc = os.path.join("src", "materials", "libvumat_jc.so")
    props = np.array([124.0e9, 0.34, 90.0e6, 292.0e6, 0.31, 0.025, 1.0], dtype=np.float64)
    nblock = 512

    rng = np.random.default_rng(42)
    e_ax = rng.uniform(-3.0e-3, -1.0e-4, size=nblock)
    deps = np.column_stack(
        (
            e_ax,
            -0.5 * e_ax,
            -0.5 * e_ax,
            rng.uniform(-1.0e-4, 1.0e-4, size=nblock),
            rng.uniform(-1.0e-4, 1.0e-4, size=nblock),
            rng.uniform(-1.0e-4, 1.0e-4, size=nblock),
        )
    )
    s_old = np.zeros((nblock, 6), dtype=np.float64)
    sdv_old = np.zeros((nblock, 2), dtype=np.float64)
    e_old = np.zeros(nblock, dtype=np.float64)
    rho = np.full(nblock, 8960.0, dtype=np.float64)

    # --- 2. Execute OpenMP chunked path (nblock=512) vs. point-by-point serial path ---
    s_chunked, sdv_chunked, ie_chunked, pd_chunked = vumat_update_block(
        props=props, straininc=deps, stressold=s_old, stateold=sdv_old,
        enerinternold=e_old, enerinelasold=e_old, density=rho, dt=1e-6,
        cmname="JC_COPPER", lib_path=lib_jc,
    )

    s_ref = np.empty_like(s_chunked)
    sdv_ref = np.empty_like(sdv_chunked)
    ie_ref = np.empty_like(ie_chunked)
    pd_ref = np.empty_like(pd_chunked)
    for i in range(nblock):
        s_i, sdv_i, ie_i, pd_i = vumat_update_block(
            props=props, straininc=deps[i:i + 1], stressold=s_old[i:i + 1],
            stateold=sdv_old[i:i + 1], enerinternold=e_old[i:i + 1],
            enerinelasold=e_old[i:i + 1], density=rho[i:i + 1], dt=1e-6,
            cmname="JC_COPPER", lib_path=lib_jc,
        )
        s_ref[i], sdv_ref[i], ie_ref[i], pd_ref[i] = s_i[0], sdv_i[0], ie_i[0], pd_i[0]

    # --- 3. Passing criteria: mixed elastic/plastic response and bit-for-bit parity ---
    assert np.any(pd_chunked > 0.0) and np.any(pd_chunked == 0.0)
    assert np.std(s_chunked[:, 0]) > 0.0
    assert np.allclose(s_chunked, s_ref, atol=0.0, rtol=0.0)
    assert np.allclose(sdv_chunked, sdv_ref, atol=0.0, rtol=0.0)
    assert np.allclose(ie_chunked, ie_ref, atol=0.0, rtol=0.0)
    assert np.allclose(pd_chunked, pd_ref, atol=0.0, rtol=0.0)