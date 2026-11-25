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

    # --- 3. Passing criteria: von Mises stress matches Johnson-Cook yield surface ---
    s = state["stress"][0, 0]
    p = (s[0] + s[1] + s[2]) / 3.0
    d = np.array([s[0] - p, s[1] - p, s[2] - p, s[3], s[4], s[5]])
    q_vm = np.sqrt(1.5 * (d[0]**2 + d[1]**2 + d[2]**2 + 2.0 * (d[3]**2 + d[4]**2 + d[5]**2)))

    ep_bar = state["statev"][0, 0, 0]
    ep_dot = state["statev"][0, 0, 1]
    A, B, n, C, epsdot0 = 90.0e6, 292.0e6, 0.31, 0.025, 1.0
    sy_expected = (A + B * (ep_bar**n)) * (1.0 + C * np.log(max(ep_dot / epsdot0, 1.0)))

    assert ep_bar > 0.05
    assert np.isclose(q_vm, sy_expected, rtol=1e-6)


def test_openmp_chunking_invariance_jc():
    """
    Verify OpenMP chunking invariance (nblock=512 > 128 vs. nblock=1) for vumat_jc.f.

    Method: Evaluates 512 identical elastoplastic quadrature points in parallel OpenMP
    chunks via vumat_pywrap.f90 and compares every output array against a serial nblock=1 call.
    Passing criteria: Bit-for-bit parity (atol=0.0, rtol=0.0) across Cauchy stress,
    state variables (STATEV), specific internal energy, and specific inelastic energy.
    """
    # --- 1. Prepare 512 identical elastoplastic quadrature points ---
    lib_jc = os.path.join("src", "materials", "libvumat_jc.so")
    props = np.array([124.0e9, 0.34, 90.0e6, 292.0e6, 0.31, 0.025, 1.0], dtype=np.float64)
    nblock = 512

    deps = np.tile(np.array([-2e-3, 1e-3, 1e-3, 5e-4, 0.0, 0.0]), (nblock, 1))
    s_old = np.zeros((nblock, 6), dtype=np.float64)
    sdv_old = np.zeros((nblock, 2), dtype=np.float64)
    e_old = np.zeros(nblock, dtype=np.float64)
    rho = np.full(nblock, 8960.0, dtype=np.float64)

    # --- 2. Execute OpenMP chunked path (nblock=512) vs. direct path (nblock=1) ---
    s_chunked, sdv_chunked, ie_chunked, pd_chunked = vumat_update_block(
        props=props, straininc=deps, stressold=s_old, stateold=sdv_old,
        enerinternold=e_old, enerinelasold=e_old, density=rho, dt=1e-6,
        cmname="JC_COPPER", lib_path=lib_jc,
    )
    s_ref, sdv_ref, ie_ref, pd_ref = vumat_update_block(
        props=props, straininc=deps[:1], stressold=s_old[:1], stateold=sdv_old[:1],
        enerinternold=e_old[:1], enerinelasold=e_old[:1], density=rho[:1], dt=1e-6,
        cmname="JC_COPPER", lib_path=lib_jc,
    )

    # --- 3. Passing criteria: exact bit-for-bit determinism across threads ---
    assert np.allclose(s_chunked, s_ref[0], atol=0.0, rtol=0.0)
    assert np.allclose(sdv_chunked, sdv_ref[0], atol=0.0, rtol=0.0)
    assert np.allclose(ie_chunked, ie_ref[0], atol=0.0, rtol=0.0)
    assert np.allclose(pd_chunked, pd_ref[0], atol=0.0, rtol=0.0)