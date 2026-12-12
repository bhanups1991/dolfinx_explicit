"""
Discrete energy conservation benchmark for 3D explicit central-difference time integration.

Tests conducted:
  1. test_3d_discrete_energy_conservation -- Verifies symplectic boundedness of total
     mechanical energy (KE + IE) in a free-oscillating 3D finite-strain elastic Hex8 bar
     (Belytschko et al., 2014, Ch. 6; Hughes, 2000).
"""
import numpy as np
from mpi4py import MPI
from dolfinx import mesh

from src.preprocessing.config import MaterialConfig
from src.materials.vumat_material import VUMATMaterialModel
from src.solvers.explicit_driver import ExplicitDynamicsSolver


def run_3d_elastic_bar_explicit(
    comm, n_steps: int = 250, dt: float = 1e-7, return_history: bool = False
):
    """Integrate a fixed-fixed 3D elastic Hex8 bar through ExplicitDynamicsSolver."""
    L = 0.04
    domain = mesh.create_box(
        comm, [[0.0, 0.0, 0.0], [L, 0.01, 0.01]], [8, 2, 2],
        cell_type=mesh.CellType.hexahedron,
    )
    material = MaterialConfig(rho=8960.0, E=124.0e9, nu=0.34)
    model = VUMATMaterialModel.from_johnson_cook(
        material, E=124.0e9, nu=0.34, A=100.0e9, B=0.0, n=1.0, C=0.0, ndim=3
    )

    dirichlet_bcs = [
        (0, lambda c: np.isclose(c[:, 0], 0.0) | np.isclose(c[:, 0], L)),
    ]
    v0 = lambda c: np.column_stack(
        (5.0 * np.sin(np.pi * c[:, 0] / L), np.zeros(len(c)), np.zeros(len(c)))
    )

    solver = ExplicitDynamicsSolver(
        domain=domain,
        material=material,
        constitutive_model=model,
        nlgeom=True,
        f_bar=False,
        bulk_viscosity=False,
        dirichlet_bcs=dirichlet_bcs,
        v0=v0,
    )
    ke0 = comm.allreduce(
        0.5 * float(np.dot(solver.m_own, solver.v_init * solver.v_init)), op=MPI.SUM
    )
    u, history = solver.run(t_end=n_steps * dt, dt=dt, sample_every=1)

    max_rel_err = max(h["err"] for h in history)
    ke = history[-1]["KE"]
    ie = history[-1]["IE"]
    pd = history[-1]["PD"]
    u_l2 = np.sqrt(
        comm.allreduce(
            float(np.dot(u.x.array[:solver.n_own], u.x.array[:solver.n_own])), op=MPI.SUM
        )
    )
    if return_history:
        return ke0, ke, ie, pd, max_rel_err, u_l2, history
    return ke0, ke, ie, pd, max_rel_err, u_l2


def test_3d_discrete_energy_conservation():
    """Verify full KE <-> IE exchange and bounded discrete energy over >2 wave cycles."""
    ke0, ke, ie, pd, max_rel_err, _, history = run_3d_elastic_bar_explicit(
        MPI.COMM_WORLD, n_steps=250, dt=1e-7, return_history=True
    )
    min_ke = min(h["KE"] for h in history)
    max_ie = max(h["IE"] for h in history)

    assert ke0 > 0.0
    assert min_ke < 0.05 * ke0, "Rigid-body kinetic energy should be absent"
    assert max_ie > 0.95 * ke0, "Expect near-complete KE -> IE transfer"
    assert pd == 0.0
    assert max_rel_err < 1e-3