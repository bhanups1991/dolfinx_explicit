
"""General-purpose 2D/3D finite-strain explicit dynamics driver for DOLFINx + VUMAT."""

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh
from dolfinx.fem import petsc

from preprocessing.fem_fields import FieldBuilder
from solvers.explicit_forces import ExplicitForceAssembler


class ExplicitDynamicsSolver:
    """High-level explicit central-difference driver with zero MPI/PETSc boilerplate."""

    def __init__(
        self,
        domain,
        material,
        constitutive_model,
        nlgeom: bool = True,
        f_bar: bool = True,
        bulk_viscosity: bool = True,
        b1: float = 0.06,
        b2: float = 1.2,
        dirichlet_bcs=None,
        v0=None,
        facet_tags=None,
    ):
        self.comm = domain.comm
        self.domain = domain
        self.material = material
        self.model = constitutive_model

        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_connectivity(fdim, tdim)
        if facet_tags is None:
            empty = np.array([], dtype=np.int32)
            facet_tags = mesh.meshtags(domain, fdim, empty, empty)

        self.fields = FieldBuilder(domain, finite_strain=nlgeom)
        self.fields.build()
        self.u = fem.Function(self.fields.V, name="u")

        self.assembler = ExplicitForceAssembler(
            domain, facet_tags, self.fields, constitutive_model, material,
            f_bar=f_bar, bulk_viscosity=bulk_viscosity, b1=b1, b2=b2,
        )
        self.assembler.build_cached_forms(self.u)

        bs = self.fields.V.dofmap.index_map_bs
        self.n_loc = self.fields.V.dofmap.index_map.size_local
        self.n_own = self.n_loc * bs
        self.m_own = self.assembler.m_array[:self.n_own]
        self.coords = self.fields.V.tabulate_dof_coordinates()[:self.n_loc]

        # Build constrained DOF indices from list of (component, predicate(coords))
        fixed = []
        for comp, pred in (dirichlet_bcs or []):
            nodes = np.where(pred(self.coords))[0]
            fixed.append(nodes * bs + comp)
        self.fixed_dofs = np.unique(np.concatenate(fixed)) if fixed else np.array([], dtype=np.int64)

        # Initial velocity field
        v_init = v0(self.coords) if callable(v0) else np.zeros((self.n_loc, bs), dtype=np.float64)
        self.v_init = np.asarray(v_init, dtype=np.float64).reshape(-1)
        self.v_init[self.fixed_dofs] = 0.0

        # Allocate quadrature-point VUMAT state
        n_cells = domain.topology.index_map(tdim).size_local
        n_qp = self.assembler.n_qp
        self.state = {
            "stress": np.zeros((n_cells, n_qp, 6), dtype=np.float64),
            "statev": np.zeros((n_cells, n_qp, constitutive_model.nstatev), dtype=np.float64),
            "enerintern": np.zeros((n_cells, n_qp), dtype=np.float64),
            "enerinelas": np.zeros((n_cells, n_qp), dtype=np.float64),
            "density": np.full((n_cells, n_qp), material.rho, dtype=np.float64),
        }


    def run(self, t_end: float, cfl: float = 0.5, dt: float | None = None, sample_every: int = 25):
        if dt is None:
            h_loc = float(np.min(self.assembler.L_e_cells)) if self.assembler.L_e_cells.size else np.inf
            h_min = self.comm.allreduce(h_loc, op=MPI.MIN)
            dt_base = cfl * h_min / self.assembler.c_d
        else:
            dt_base = float(dt)
        
        v_half = self.v_init.copy()
        ke0 = self.comm.allreduce(0.5 * float(np.dot(self.m_own, v_half * v_half)), op=MPI.SUM)

        t, step, dt_prev = 0.0, 0, dt_base
        history = []

        tol_ = 1e-15 * max(1.0, t_end)
        while t < t_end - tol_:
            if dt is None:
                lam_min = self.comm.allreduce(self.assembler.lambda_min_local, op=MPI.MIN)
                dt_cur = min(dt_base * max(lam_min, 0.1), t_end - t)
            else:
                dt_cur = min(dt_base, t_end - t)
                
            self.u.x.array[:self.n_own] += dt_cur * v_half
            self.u.x.array[self.fixed_dofs] = 0.0
            self.u.x.scatter_forward()

            t += dt_cur
            step += 1
            self.assembler.update_stress_with_vumat(
                dt=dt_cur, constitutive_state=self.state, steptime=t, totaltime=t
            )

            with self.assembler.f_int.localForm() as loc:
                loc.set(0.0)
            petsc.assemble_vector(self.assembler.f_int, self.assembler.internal_form)
            self.assembler.f_int.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
            )

            a = -self.assembler.f_int.array[:self.n_own] / self.m_own
            a[self.fixed_dofs] = 0.0

            v_sync = v_half + 0.5 * dt_cur * a
            v_half = v_half + 0.5 * (dt_prev + dt_cur) * a
            v_half[self.fixed_dofs] = 0.0
            dt_prev = dt_cur

            if step == 1 or step % sample_every == 0 or t >= t_end - tol_:
                ke = self.comm.allreduce(0.5 * float(np.dot(self.m_own, v_sync * v_sync)), op=MPI.SUM)
                ie, pd, _, _ = self.assembler.compute_internal_energy(self.state)
                err = abs((ke + ie) - ke0) / max(ke0, 1e-12)
                history.append({"step": step, "t": t, "KE": ke, "IE": ie, "PD": pd, "err": err})

        return self.u, history