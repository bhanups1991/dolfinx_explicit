# ---
# block 6: EXPLICIT APPROACH: internal and external force assembly
# ---
import ufl
import numpy as np
from mpi4py import MPI
from dolfinx import fem
from petsc4py import PETSc
from dolfinx.fem import petsc
import dolfinx as dfx

import basix
import basix.ufl

from preprocessing.constants import *
from preprocessing.fem_fields import FieldBuilder
from materials.vumat_material import VUMATMaterialModel
from preprocessing.config import MaterialConfig

from solvers.kinematics import (
    corotational_strain_increment,
    corotational_to_pk1,
    min_principal_stretch,
    pack_vumat_defgrad,
    pack_vumat_stretch,
    polar_decomposition,
    apply_f_bar,
)

class ExplicitForceAssembler:
    """
    Assembles internal and external nodal forces for explicit time integration.

    - Uses small-strain kinematics via FieldBuilder.eps(u).
    - Uses a purely elastic stress (from MaterialConfig) as a placeholder.
    - External force from scalar traction on the PROXIMALEND boundary.
    """

    def __init__(self, domain, facet_tags, 
                 fields: FieldBuilder, 
                 material_model: VUMATMaterialModel, 
                 material: MaterialConfig, 
                 f_bar: bool = False,
                 bulk_viscosity: bool = False,
                 b1: float = 0.06,
                 b2: float = 1.2
                 ):
        self.domain = domain
        self.facet_tags = facet_tags
        self.fields = fields
        self.material = material
        self.material_model = material_model
        self.f_bar = f_bar
        self.bulk_viscosity = bulk_viscosity
        self.b1 = b1
        self.b2 = b2
        
        # Dilatational wave speed c_d and reference element charaacteristic length L_e
        E, nu, rho = material.E, material.nu, material.rho
        self.c_d = float(np.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))))
        tdim = domain.topology.dim
        n_cells = domain.topology.index_map(tdim).size_local
        h_circ = domain.h(tdim, np.arange(n_cells, dtype=np.int32))
        self.L_e_cells = (h_circ / np.sqrt(tdim))[:, None] # (n_cells, 1), approx edge length
        
        self.dx = ufl.Measure("dx", domain=self.domain)
        self.ds = ufl.Measure("ds", domain=self.domain, subdomain_data=self.facet_tags)
        self.dim = self.domain.geometry.dim
        self._forms_built = False
        
        # minimum principal stretch across locally owned quadrature points (holzapfel 2000 ch 2)
        self.lambda_min_local = 1.0
        
        
    def build_cached_forms(self, u):
        """
        Build all reusable UFL/PETSc objects once.
        Call this once in setup() after self.u is created.
        """
        if self._forms_built:
            return

        self.u = u
        V = self.fields.V
        self.v = ufl.TestFunction(V)
        self.du = fem.Function(V, name="du")

        # kinematics ufl expressions
        if self.fields.finite_strain:
            # deformation gradient and green-lagrange strain for visualization
            I = ufl.Identity(self.dim)
            self.F_ufl = I + ufl.grad(self.u)
            self.eps_u = 0.5 * (self.F_ufl.T * self.F_ufl - I)
            self.epsinc_ufl = None
        else:
            # small-strain kinematics
            self.eps_u = self.fields.eps(self.u)
            self.epsinc_ufl = self.fields.eps(self.du)

        self.W_tensor = fem.functionspace(self.domain, ("Lagrange", 1, (self.dim, self.dim)))       # under the hood, both Lagrange and CG mean C0 continuous Lagrangian finite element space
        self.W_sigma_dg = fem.functionspace(self.domain, ("DG", 0, (self.dim, self.dim)))

        # 2x2 gauss integration for q1 quadrilateral elements
        self.quad_degree = 2
        self.nqp = 4

        quad_element = basix.ufl.quadrature_element(self.domain.basix_cell(), value_shape=(self.dim, self.dim), scheme="default", degree=self.quad_degree)
        self.W_sigma_q = fem.functionspace(self.domain, quad_element)
        self.sigma_q = fem.Function(self.W_sigma_q, name="sigma_quadrature")
        self.epsinc_q = fem.Function(self.W_sigma_q, name="epsinc_quadrature")
        
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        num_cells_with_ghosts = cell_map.size_local + cell_map.num_ghosts
        self.n_qp = self.sigma_q.x.array.size // (num_cells_with_ghosts * self.dim * self.dim)
        self.nqp = self.n_qp
        
        if not self.fields.finite_strain:
            self.epsinc_q_expression = fem.Expression(
                self.epsinc_ufl,
                self.W_sigma_q.element.interpolation_points,
            )
        
        self.eps_q = fem.Function(self.W_sigma_q, name="strain_quadrature")
        self.eps_q_expression = fem.Expression(self.eps_u, self.W_sigma_q.element.interpolation_points)

        # deformation gradient quadrature field for finite-strain kinematics
        if self.fields.finite_strain:
            self.F_q = fem.Function(self.W_sigma_q, name="defgrad_quadrature")
            self.F_q_expression = fem.Expression(self.F_ufl, self.W_sigma_q.element.interpolation_points)

        # dg0 stress retained only for visualization
        self.sigma_dg = fem.Function(self.W_sigma_dg, name="sigma_dg")
        self.eps_dg = fem.Function(self.W_sigma_dg, name="strain_cell_average")
        self.sigma_projection = fem.Function(self.W_tensor, name="sigma")
        self.eps_projection = fem.Function(self.W_tensor, name="eps_u")
        self.epsinc_projection = fem.Function(self.W_tensor, name="epsinc")
        self.sigma_expression = fem.Expression(self.sigma_dg, self.W_tensor.element.interpolation_points)
        self.eps_expression = fem.Expression(self.eps_u, self.W_tensor.element.interpolation_points)

        # internal force form using full gradient for asymmetric pk1 stress in finite strain
        dx_quad = ufl.Measure("dx", domain=self.domain, metadata={"quadrature_degree": self.quad_degree})
        if self.fields.finite_strain:
            internal_ufl = ufl.inner(self.sigma_q, ufl.grad(self.v)) * dx_quad
        else:
            internal_ufl = ufl.inner(self.sigma_q, self.fields.eps(self.v)) * dx_quad

        self.internal_form = fem.form(internal_ufl)
        self.f_int = petsc.assemble_vector(self.internal_form)

        # external force (works in both 2D and 3D)
        zero_vec = np.zeros(self.dim, dtype=dfx.default_scalar_type)
        unit_x = np.zeros(self.dim, dtype=dfx.default_scalar_type)
        unit_x[0] = 1.0

        self.traction = fem.Constant(self.domain, zero_vec)
        self.external_ufl = ufl.dot(self.traction, self.v) * self.ds(PROXIMALEND)
        self.external_form = fem.form(self.external_ufl)
        self.f_ext = fem.petsc.assemble_vector(self.external_form)

        # precompute unit external force vector for fast scaling in time loop
        self.traction.value[:] = unit_x
        with self.f_ext.localForm() as loc:
            loc.set(0.0)
        petsc.assemble_vector(self.f_ext, self.external_form)
        self.f_ext.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        bs = self.fields.V.dofmap.index_map_bs
        n_owned_dofs = self.fields.V.dofmap.index_map.size_local * bs
        self.f_ext_unit_owned = self.f_ext.array[:n_owned_dofs].copy()
        self.traction.value[:] = zero_vec

        # time-invariant lumped mass on reference configuration
        Q = fem.functionspace(self.domain, ("Lagrange", 1))
        q = ufl.TestFunction(Q)
        mass_form_ufl = self.material.rho * q * self.dx
        self.m_scalar = fem.petsc.assemble_vector(fem.form(mass_form_ufl))
        self.m_scalar.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        m_array_scalar = self.m_scalar.array
        block_size = self.fields.V.dofmap.index_map_bs
        self.m_array = np.repeat(m_array_scalar, block_size)

        # internal energy from accumulated vumat specific internal energy
        self.Q0_energy = fem.functionspace(self.domain, ("DG", 0))

        # precompute constant cell volumes for fast numpy energy integration
        num_cells = self.domain.topology.index_map(self.domain.topology.dim).size_local
        q0_test = ufl.TestFunction(self.Q0_energy)
        vol_vec = fem.petsc.assemble_vector(fem.form(1.0 * q0_test * self.dx))
        self._cell_volumes = vol_vec.array[:num_cells].copy()

        self._forms_built = True
        
    
    def assemble_external_force(self, traction):
        """
        Assemble external nodal force vector f_ext from boundary traction on PROXIMALEND.

        Parameters
        ----------
        traction : float
            Scalar pressure value p(t) [Pa] applied along the x-direction.

        Returns
        -------
        PETSc.Vec
            Assembled external nodal force vector with parallel ghost contributions summed.
        """
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before assembly.")

        # Update the traction constant for the current time step
        self.traction.value[:] = dfx.default_scalar_type((traction, 0.0))

        # Zero both locally owned and ghost entries before assembly.
        # Note: f_ext.set(0.0) only clears owned entries, which would cause
        # stale ghost values to accumulate across time steps during reverse scatter.
        with self.f_ext.localForm() as loc:
            loc.set(0.0)

        # Assemble element contributions into local owned and ghost entries
        petsc.assemble_vector(self.f_ext, self.external_form)

        # Sum ghost contributions onto their owning MPI ranks
        self.f_ext.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

        return self.f_ext
    
    
    def get_external_force_owned(self, traction):
        """Return locally owned external nodal force vector by scaling the cached unit vector."""
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before assembly.")
        return traction * self.f_ext_unit_owned
    

    def assemble_internal_force(self):
        """
        Assemble internal nodal forces from the quadrature-point stress field (sigma_q).

        Returns
        -------
        PETSc.Vec
            Assembled internal nodal force vector with parallel ghost contributions summed.
        """
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before assembly.")

        # Zero both locally owned and ghost entries before assembly.
        # Note: f_int.set(0.0) leaves ghost entries uncleared, causing
        # Partition-boundary forces to accumulate exponentially in MPI runs.
        with self.f_int.localForm() as loc:
            loc.set(0.0)

        # Assemble element contributions into local owned and ghost entries
        petsc.assemble_vector(
            self.f_int,
            self.internal_form,
        )

        # Sum ghost contributions onto their owning MPI ranks
        self.f_int.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

        return self.f_int

    def assemble_mass_lumped(self):
        """
        Return the precomputed lumped mass vector.
        """
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before mass assembly.")
        return self.m_array

    def compute_internal_energy(self, constitutive_state, du_array=None, project_fields=False):
        """
        Compute accumulated internal energy:

            IE = integral(rho * enerintern * dx)

        enerintern is the VUMAT accumulated specific internal energy [J/kg].

        Returns
        -------
        ie : float
            Global internal energy [J] for the 2D plane-strain model
            with the specified out-of-plane thickness convention.
        sigma_projection : fem.Function | None
        eps_projection : fem.Function | None
        """

        if not self._forms_built:
            raise RuntimeError(
                "Call build_cached_forms(u) before energy evaluation."
            )

        # Initialise energy history if this is the initial t = 0 evaluation.
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)

        num_cells = cell_map.size_local
        num_cells_with_ghosts = num_cells + cell_map.num_ghosts

        
        # Read accumulated energy from simulation-owned constitutive state.
        enerintern = constitutive_state["enerintern"]
        enerinelas = constitutive_state["enerinelas"]
        density = constitutive_state["density"]

        if enerintern.shape != (num_cells, self.n_qp):
            print(enerintern.shape)
            raise ValueError("Internal energy array has incorrect cell count.")

        if enerinelas.shape != (num_cells,self.n_qp):
            raise ValueError("Inelastic energy array has incorrect cell count.")

        if density.shape != (num_cells, self.n_qp):
            raise ValueError("Density array has incorrect cell count.")


        # Integrate energy over locally owned cells using precomputed cell volumes
        ie_local = float(np.dot(self._cell_volumes, np.mean(density * enerintern, axis=1)))
        e_inelas_local = float(np.dot(self._cell_volumes, np.mean(density * enerinelas, axis=1)))

        # Global MPI reductions
        ie = self.domain.comm.allreduce(ie_local, op=MPI.SUM)
        e_inelas = self.domain.comm.allreduce(e_inelas_local, op=MPI.SUM)

        # Optional field projections (only computed on save steps)
        if project_fields:
            self.eps_q.interpolate(self.eps_q_expression)
            n_comp = self.dim * self.dim
            n_qp = self.sigma_q.x.array.size // (num_cells_with_ghosts * n_comp)
            eps_q = self.eps_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
            eps_dg = self.eps_dg.x.array.reshape(num_cells_with_ghosts, n_comp)

            # Compute cell-average strain for owned cells only
            eps_dg[:num_cells, :] = np.mean(eps_q[:num_cells, :, :], axis=1)
            self.eps_dg.x.scatter_forward()

            if du_array is not None:
                self.du.x.array[:] = du_array

            self.eps_projection.interpolate(self.eps_expression)
            self.sigma_projection.interpolate(self.sigma_expression)

            return ie, e_inelas, self.sigma_projection, self.eps_projection

        return ie, e_inelas, None, None

    def update_stress_with_vumat(self, dt, constitutive_state, steptime=0.0, totaltime=0.0):
        """
        Update stress at all integration points using the Fortran VUMAT.
        Supports both small-strain and Total Lagrangian finite-strain modes.
        """
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        num_cells = cell_map.size_local
        num_cells_with_ghosts = num_cells + cell_map.num_ghosts
        n_comp = self.dim * self.dim
        n_qp = self.sigma_q.x.array.size // (num_cells_with_ghosts * n_comp)

        # evaluate kinematic increments at quadrature points
        vumat_kinematics = {}

        if self.fields.finite_strain:
            # evaluate updated deformation gradient on reference mesh
            self.F_q.interpolate(self.F_q_expression)
            F_all = self.F_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
            F_new = F_all[:num_cells, :, :].copy()
            
            F_raw = F_new
            if self.f_bar:
                F_new, J_bar = apply_f_bar(F_raw, dim=self.domain.geometry.dim)

            # initialize previous deformation gradient to identity on first step
            if "defgrad" not in constitutive_state:
                eye_flat = np.eye(self.dim, dtype=np.float64).reshape(1, 1, n_comp)
                constitutive_state["defgrad"] = np.broadcast_to(
                    eye_flat, (num_cells, n_qp, n_comp)
                ).copy()
            F_old = constitutive_state["defgrad"]

            # polar decomposition and green-naghdi co-rotational strain increment
            _, U_old, J_old = polar_decomposition(F_old, self.dim)
            R_new, U_new, J_new = polar_decomposition(F_new, self.dim)

            # current midpoint density from mass conservation rho = rho_0 / J (holzapfel 2000 ch 4)
            J_mid = 0.5 * (J_old + J_new)
            density_current = self.material.rho / J_mid

            # global minimum principal stretch for dynamic CFL scaling
            self.lambda_min_local = min_principal_stretch(U_new, self.dim)

            straininc_voigt = corotational_strain_increment(F_old, F_new, self.dim)

            vumat_kinematics["defgradold"] = pack_vumat_defgrad(F_old, self.dim)
            vumat_kinematics["defgradnew"] = pack_vumat_defgrad(F_new, self.dim)
            vumat_kinematics["stretchold"] = pack_vumat_stretch(U_old, self.dim)
            vumat_kinematics["stretchnew"] = pack_vumat_stretch(U_new, self.dim)
        else:
            # evaluate small-strain increments at quadrature points
            self.epsinc_q.interpolate(self.epsinc_q_expression)
            epsinc_all = self.epsinc_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
            epsinc = epsinc_all[:num_cells, :, :]

            # convert to 6-component vumat voigt notation [xx, yy, zz, xy, yz, zx]
            straininc_voigt = np.zeros((num_cells, n_qp, 6), dtype=np.float64)
            if self.dim == 2:
                straininc_voigt[:, :, 0] = epsinc[:, :, 0]  # xx
                straininc_voigt[:, :, 1] = epsinc[:, :, 3]  # yy
                straininc_voigt[:, :, 3] = epsinc[:, :, 1]  # xy
            else:
                straininc_voigt[:, :, 0] = epsinc[:, :, 0]  # xx
                straininc_voigt[:, :, 1] = epsinc[:, :, 4]  # yy
                straininc_voigt[:, :, 2] = epsinc[:, :, 8]  # zz
                straininc_voigt[:, :, 3] = epsinc[:, :, 1]  # xy
                straininc_voigt[:, :, 4] = epsinc[:, :, 5]  # yz
                straininc_voigt[:, :, 5] = epsinc[:, :, 6]  # zx
            straininc_voigt = straininc_voigt.reshape(-1, 6)

        # read committed constitutive state
        stressold = constitutive_state["stress"]
        stateold = constitutive_state["statev"]
        enerinternold = constitutive_state["enerintern"]
        enerinelasold = constitutive_state["enerinelas"]
        density = constitutive_state["density"]

        expected_stress_shape = (num_cells, n_qp, 6)
        expected_state_shape = (num_cells, n_qp, self.material_model.nstatev)
        expected_energy_shape = (num_cells, n_qp)

        if stressold.shape != expected_stress_shape:
            raise ValueError(
                f"Expected stress shape {expected_stress_shape}; "
                f"received {stressold.shape}."
            )
        if stateold.shape != expected_state_shape:
            raise ValueError(
                f"Expected statev shape {expected_state_shape}; "
                f"received {stateold.shape}."
            )
        if enerinternold.shape != expected_energy_shape:
            raise ValueError("Internal energy state has incorrect shape.")
        if enerinelasold.shape != expected_energy_shape:
            raise ValueError("Inelastic energy state has incorrect shape.")
        if density.shape != expected_energy_shape:
            raise ValueError("Density state has incorrect shape.")

        # flatten cell and quadrature-point dimensions for vumat
        stressold_voigt = stressold.reshape(-1, 6)
        stateold_voigt = stateold.reshape(-1, self.material_model.nstatev)
        enerinternold_voigt = enerinternold.reshape(-1)
        enerinelasold_voigt = enerinelasold.reshape(-1)

        if self.fields.finite_strain:
            density_voigt = density_current.reshape(-1)
        else:
            density_voigt = density.reshape(-1)

        stressnew_voigt, statenew, enerinternnew, enerinelasnew = (
            self.material_model.stress_and_state_update(
                straininc_voigt=straininc_voigt,
                stressold_voigt=stressold_voigt,
                stateold=stateold_voigt,
                enerinternold=enerinternold_voigt,
                enerinelasold=enerinelasold_voigt,
                density=density_voigt,
                dt=dt,
                steptime=steptime,
                totaltime=totaltime,
                **vumat_kinematics,
            )
        )

        # commit updated constitutive state in co-rotational frame
        stressold_voigt[:] = stressnew_voigt
        stateold_voigt[:] = statenew
        enerinternold_voigt[:] = enerinternnew
        enerinelasold_voigt[:] = enerinelasnew

        sigma_q_all = self.sigma_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
        sigma_q = sigma_q_all[:num_cells, :, :]
        sigma_dg_all = self.sigma_dg.x.array.reshape(num_cells_with_ghosts, n_comp)
        sigma_dg = sigma_dg_all[:num_cells, :]

        if self.fields.finite_strain:
            # Commit (projected) deformation gradient
            F_old[:] = F_new

            # Optional linear + quadratic bulk viscosity (excluded from VUMAT state)
            if self.bulk_viscosity and dt > 0.0:
                rho_qp = constitutive_state["density"]  # (n_cells, n_qp)
                eps_v_dot = (
                    straininc_voigt[..., 0]
                    + straininc_voigt[..., 1]
                    + straininc_voigt[..., 2]
                ).reshape(rho_qp.shape) / dt
                L_e = self.L_e_cells * (J_new.reshape(rho_qp.shape) ** (1.0 / self.dim))
                p_lin = self.b1 * rho_qp * self.c_d * L_e * eps_v_dot
                eps_v_comp = np.minimum(eps_v_dot, 0.0)
                p_quad = -(self.b2 ** 2) * rho_qp * (L_e ** 2) * (eps_v_comp ** 2)
                p_bv = (p_lin + p_quad).reshape(stressnew_voigt.shape[:-1])

                stress_for_pk1 = stressnew_voigt.copy()
                stress_for_pk1[..., 0] += p_bv
                stress_for_pk1[..., 1] += p_bv
                stress_for_pk1[..., 2] += p_bv
            else:
                stress_for_pk1 = stressnew_voigt

            F_pullback = F_raw if self.f_bar else F_new
            J_pullback = J_bar if self.f_bar else J_new
            P_new, sigma_spatial = corotational_to_pk1(
                stress_for_pk1, F_pullback, R_new, J_pullback, self.dim
            )
            sigma_q[:, :, :] = P_new
            sigma_dg[:, :] = np.mean(sigma_spatial, axis=1)
        else:
            # store small-strain stress at quadrature points and dg0 cell average
            stress = stressnew_voigt.reshape(num_cells, n_qp, 6)
            voigt_to_tensor = [0, 3, 3, 1] if self.dim == 2 else [0, 3, 5, 3, 1, 4, 5, 4, 2]
            sigma_q[:, :, :] = stress[:, :, voigt_to_tensor]
            sigma_dg[:, :] = np.mean(sigma_q, axis=1)

        self.sigma_dg.x.scatter_forward()