# ---
# block 6: EXPLICIT APPROACH: internal and external force assembly
# ---
from typing import Optional, Tuple

import basix
import basix.ufl
import dolfinx as dfx
from dolfinx import fem
from dolfinx.fem import petsc
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

from materials.vumat_material import VUMATMaterialModel
from preprocessing.config import MaterialConfig
from preprocessing.constants import *
from preprocessing.fem_fields import FieldBuilder

# Corotational and large-deformation kinematic utilities
from solvers.kinematics import (
    StressRateMode,
    apply_f_bar,
    check_jacobian_validity,
    corotate_strain_and_stress,
    corotational_strain_increment,
    corotational_to_pk1,
    jaumann_step_rotation,
    min_principal_stretch,
    pack_vumat_defgrad,
    pack_vumat_stretch,
    polar_decomposition,
    push_forward_stress,
)


def _tri_area_2d(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Return 2D planar triangle area via scalar 2D cross product without NumPy 2.0 2D-vector warnings."""
    # | (x1 - x0)*(y2 - y0) - (y1 - y0)*(x2 - x0) | / 2
    return float(
        0.5 * abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
    )


def compute_characteristic_lengths(domain: dfx.mesh.Mesh) -> Tuple[np.ndarray, float]:
    """
    Compute geometry-safe reference characteristic element lengths L_e (shape: (n_local_cells,))
    and max aspect ratio across local cells on the reference configuration:
- 3D Hex8: V_e / max_face_area A_f  (exact thickness on rectangular boxes)
- 2D Quad4: A_e / max_edge_len l_g
- 3D Tet4: min(3*V_e / max_face_area A_f, 6*V_e / sum_face_area A_f)
- 2D Tri3: min(2*A_e / max_edge_len l_g, 4*A_e / sum_edge_len l_g)
    """
    tdim = domain.topology.dim
    fdim = tdim - 1

    # Ensure topological cell-to-facet and facet-to-vertex connectivities exist before querying links
    domain.topology.create_connectivity(tdim, fdim)
    domain.topology.create_connectivity(fdim, 0)

    imap = domain.topology.index_map(tdim)
    n_cells = imap.size_local

    # Handle empty partitions gracefully (e.g., when rank count exceeds cell count)
    if n_cells == 0:
        return np.empty(0, dtype=np.float64), 1.0

    cell_indices = np.arange(n_cells, dtype=np.int32)
    cell_name = domain.ufl_cell().cellname()

    # Mesh coordinates, geometry DOF map, and topological cell-facet-vertex connectivities
    x = domain.geometry.x
    dofmap = domain.geometry.dofmap
    c_to_f = domain.topology.connectivity(tdim, fdim)
    f_to_v = domain.topology.connectivity(fdim, 0)

    L_e = np.zeros(n_cells, dtype=np.float64)
    ar_est = np.ones(n_cells, dtype=np.float64)

    def _facet_area(facet_idx: int) -> float:
        """Return facet area in 3D (quad split into 2 tris, or single tri) or edge length in 2D."""
        f_verts = f_to_v.links(int(facet_idx))
        pts = x[f_verts, : domain.geometry.dim]
        if domain.geometry.dim == 3:
            if len(pts) == 4:
                # Split quad face into two triangles: (0,1,2) and (0,2,3)
                a1 = 0.5 * np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
                a2 = 0.5 * np.linalg.norm(np.cross(pts[2] - pts[0], pts[3] - pts[0]))
                return float(a1 + a2)
            if len(pts) == 3:
                # Single triangular facet area in 3D via vector cross product norm
                return float(0.5 * np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
        elif domain.geometry.dim == 2 and len(pts) == 2:
            # 2D boundary facet is an edge segment
            return float(np.linalg.norm(pts[1] - pts[0]))
        return 0.0

    def _cell_volume(cell_idx: int) -> float:
        """Return cell volume (in 3D) or area (in 2D), clamped away from zero for numerical safety."""
        gdofs = np.asarray(dofmap[int(cell_idx)], dtype=np.int32).ravel()
        pts = x[gdofs, : domain.geometry.dim]
        if domain.geometry.dim == 3:
            if cell_name == "hexahedron" and len(pts) == 8:
                # Partition hexahedron into 5 non-overlapping tetrahedra from corner coordinates
                tets = (
                    (0, 1, 3, 4),
                    (1, 2, 3, 6),
                    (1, 4, 5, 6),
                    (3, 4, 6, 7),
                    (1, 3, 4, 6),
                )
                v = 0.0
                for a, b, c_idx, d in tets:
                    v += abs(np.dot(pts[a] - pts[d], np.cross(pts[b] - pts[d], pts[c_idx] - pts[d]))) / 6.0
                return float(max(v, 1e-30))
            if cell_name == "tetrahedron" and len(pts) == 4:
                return float(abs(np.dot(pts[1] - pts[0], np.cross(pts[2] - pts[0], pts[3] - pts[0]))) / 6.0)
        elif domain.geometry.dim == 2:
            if cell_name == "quadrilateral" and len(pts) == 4:
                a1 = _tri_area_2d(pts[0], pts[1], pts[2])
                a2 = _tri_area_2d(pts[0], pts[2], pts[3])
                return float(a1 + a2)
            if cell_name == "triangle" and len(pts) == 3:
                return _tri_area_2d(pts[0], pts[1], pts[2])
        return 1e-30

    # Compute L_e and aspect ratio estimate for each locally owned cell
    for idx_i, c in enumerate(cell_indices):
        meas = _cell_volume(int(c))
        f_areas = np.array([_facet_area(f) for f in c_to_f.links(int(c))], dtype=np.float64)
        f_max = max(float(np.max(f_areas)) if f_areas.size > 0 else 1.0, 1e-30)
        f_sum = max(float(np.sum(f_areas)) if f_areas.size > 0 else 1.0, 1e-30)

        if tdim == 3 and cell_name == "hexahedron":
            # Through-thickness measure for stretched hex elements
            L_e[idx_i] = meas / f_max
        elif tdim == 3 and cell_name == "tetrahedron":
            # Minimum of shortest altitude and inscribed-sphere diameter proxy
            h_min = 3.0 * meas / f_max
            d_in = 6.0 * meas / f_sum
            L_e[idx_i] = min(h_min, d_in)
        elif tdim == 2 and cell_name == "quadrilateral":
            # Area divided by longest edge
            L_e[idx_i] = meas / f_max
        elif tdim == 2 and cell_name == "triangle":
            # Minimum of shortest altitude and incircle diameter proxy
            h_min = 2.0 * meas / f_max
            d_in = 4.0 * meas / f_sum
            L_e[idx_i] = min(h_min, d_in)
        else:
            # Generic dimension-scaled fallback for other cell topologies
            L_e[idx_i] = meas ** (1.0 / max(tdim, 1))

        # Ratio of maximum bounding-box span to L_e as a conservative aspect-ratio indicator
        gdofs = dofmap[int(c)]
        pts = x[gdofs, : domain.geometry.dim]
        span = float(np.max(np.ptp(pts, axis=0))) if pts.shape[0] > 0 else L_e[idx_i]
        ar_est[idx_i] = max(span / max(L_e[idx_i], 1e-30), 1.0)

    # Reduce maximum aspect ratio across all MPI ranks so all ranks share the same diagnostic
    local_max_ar = float(np.max(ar_est)) if ar_est.size > 0 else 1.0
    global_max_ar = float(domain.comm.allreduce(local_max_ar, op=MPI.MAX))
    return L_e, global_max_ar


class ExplicitForceAssembler:
    """
    Assembles internal and external nodal forces for explicit time integration.

    - Supports small-strain and Total Lagrangian finite-strain kinematics.
    - Integrates constitutive response via a Fortran VUMAT bridge.
    - Applies external traction on the PROXIMALEND boundary.
    """

    def __init__(
        self,
        domain,
        facet_tags,
        fields: FieldBuilder,
        material_model: VUMATMaterialModel,
        material: MaterialConfig,
        f_bar: bool = False,
        bulk_viscosity: bool = False,
        b1: float = 0.06,
        b2: float = 1.2,
        stress_rate: StressRateMode = "green_naghdi",
    ):
        # Core mesh, boundary tags, FEM fields, and material configuration
        self.domain = domain
        self.facet_tags = facet_tags
        self.fields = fields
        self.material = material
        self.material_model = material_model

        # Stabilization and shock-damping options
        self.f_bar = f_bar
        self.bulk_viscosity = bulk_viscosity
        self.b1 = b1  # Linear bulk viscosity coefficient
        self.b2 = b2  # Quadratic bulk viscosity coefficient
        
        self._last_min_stretch_cell: int = -1

        # Dilatational wave speed c_d from isotropic elastic constants
        E, nu, rho = material.E, material.nu, material.rho
        self.c_d = float(np.sqrt(E * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))))

        # Geometry-safe reference element characteristic lengths (n_cells, 1) and max aspect ratio
        L_e_1d, self.max_ref_aspect_ratio = compute_characteristic_lengths(self.domain)
        self.L_e_cells = L_e_1d[:, None]

        # Validate and normalize objective stress-rate mode
        mode = stress_rate.lower()
        if mode not in ("green_naghdi", "jaumann"):
            raise ValueError(f"Unsupported stress_rate='{stress_rate}'. Expected 'green_naghdi' or 'jaumann'.")
        self.stress_rate: StressRateMode = mode  # type: ignore[assignment]

        # Accumulated spin-frame rotation Q (shape: (n_cells, n_qp, 3, 3)) for Jaumann rate
        self._jaumann_Q: Optional[np.ndarray] = None

        # Optional step/time metadata updated by the driver for failure diagnostics
        self._current_step: int = -1
        self._current_t: float = 0.0

        # Notify rank 0 when high-aspect-ratio elements are present
        if self.domain.comm.rank == 0 and self.max_ref_aspect_ratio > 4.0:
            print(
                f"[INFO][explicit_forces] High reference aspect ratio detected (max AR ~ {self.max_ref_aspect_ratio:.1f}); "
                f"using geometry-safe L_e ({self.domain.ufl_cell().cellname()})."
            )

        # UFL volume/boundary measures and lazy form-assembly flag
        self.dx = ufl.Measure("dx", domain=self.domain)
        self.ds = ufl.Measure("ds", domain=self.domain, subdomain_data=self.facet_tags)
        self.dim = self.domain.geometry.dim
        self._forms_built = False

        # Minimum principal stretch across locally owned quadrature points (Holzapfel 2000, Ch. 2)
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

        # Kinematics UFL expressions for finite-strain vs. small-strain modes
        if self.fields.finite_strain:
            I = ufl.Identity(self.dim)
            self.F_ufl = I + ufl.grad(self.u)
            self.eps_u = 0.5 * (self.F_ufl.T * self.F_ufl - I)
            self.epsinc_ufl = None
        else:
            self.eps_u = self.fields.eps(self.u)
            self.epsinc_ufl = self.fields.eps(self.du)

        # Continuous Lagrange tensor space and cell-constant DG0 visualization spaces
        self.W_tensor = fem.functionspace(self.domain, ("Lagrange", 1, (self.dim, self.dim)))
        self.W_sigma_dg = fem.functionspace(self.domain, ("DG", 0, (self.dim, self.dim)))

        # Quadrature space for stress and strain-increment evaluation
        self.quad_degree = 2
        quad_element = basix.ufl.quadrature_element(
            self.domain.basix_cell(),
            value_shape=(self.dim, self.dim),
            scheme="default",
            degree=self.quad_degree,
        )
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

        # Deformation gradient quadrature field for finite-strain kinematics
        if self.fields.finite_strain:
            self.F_q = fem.Function(self.W_sigma_q, name="defgrad_quadrature")
            self.F_q_expression = fem.Expression(self.F_ufl, self.W_sigma_q.element.interpolation_points)

        # DG0 and nodal projections retained for post-processing / visualization
        self.sigma_dg = fem.Function(self.W_sigma_dg, name="sigma_dg")
        self.eps_dg = fem.Function(self.W_sigma_dg, name="strain_cell_average")
        self.sigma_projection = fem.Function(self.W_tensor, name="sigma")
        self.eps_projection = fem.Function(self.W_tensor, name="eps_u")
        self.epsinc_projection = fem.Function(self.W_tensor, name="epsinc")
        self.sigma_expression = fem.Expression(self.sigma_dg, self.W_tensor.element.interpolation_points)
        self.eps_expression = fem.Expression(self.eps_u, self.W_tensor.element.interpolation_points)

        # Internal force form using full gradient for asymmetric PK1 stress in finite strain
        dx_quad = ufl.Measure("dx", domain=self.domain, metadata={"quadrature_degree": self.quad_degree})
        if self.fields.finite_strain:
            internal_ufl = ufl.inner(self.sigma_q, ufl.grad(self.v)) * dx_quad
        else:
            internal_ufl = ufl.inner(self.sigma_q, self.fields.eps(self.v)) * dx_quad

        self.internal_form = fem.form(internal_ufl)
        self.f_int = petsc.assemble_vector(self.internal_form)

        # External boundary traction form on PROXIMALEND
        zero_vec = np.zeros(self.dim, dtype=dfx.default_scalar_type)
        unit_x = np.zeros(self.dim, dtype=dfx.default_scalar_type)
        unit_x[0] = 1.0

        self.traction = fem.Constant(self.domain, zero_vec)
        self.external_ufl = ufl.dot(self.traction, self.v) * self.ds(PROXIMALEND)
        self.external_form = fem.form(self.external_ufl)
        self.f_ext = fem.petsc.assemble_vector(self.external_form)

        # Precompute unit external force vector for fast scaling during time integration
        self.traction.value[:] = unit_x
        with self.f_ext.localForm() as loc:
            loc.set(0.0)
        petsc.assemble_vector(self.f_ext, self.external_form)
        self.f_ext.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        bs = self.fields.V.dofmap.index_map_bs
        n_owned_dofs = self.fields.V.dofmap.index_map.size_local * bs
        self.f_ext_unit_owned = self.f_ext.array[:n_owned_dofs].copy()
        self.traction.value[:] = zero_vec

        # Time-invariant lumped mass on reference configuration
        Q = fem.functionspace(self.domain, ("Lagrange", 1))
        q = ufl.TestFunction(Q)
        mass_form_ufl = self.material.rho * q * self.dx
        self.m_scalar = fem.petsc.assemble_vector(fem.form(mass_form_ufl))
        self.m_scalar.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        m_array_scalar = self.m_scalar.array
        block_size = self.fields.V.dofmap.index_map_bs
        self.m_array = np.repeat(m_array_scalar, block_size)

        # DG0 space and precomputed cell volumes for fast internal/inelastic energy integration
        self.Q0_energy = fem.functionspace(self.domain, ("DG", 0))
        num_cells = self.domain.topology.index_map(self.domain.topology.dim).size_local
        q0_test = ufl.TestFunction(self.Q0_energy)
        vol_vec = fem.petsc.assemble_vector(fem.form(1.0 * q0_test * self.dx))
        self._cell_volumes = vol_vec.array[:num_cells].copy()

        self._forms_built = True

    def assemble_external_force(self, traction):
        """
        Assemble external nodal force vector f_ext from boundary traction on PROXIMALEND.
        """
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before assembly.")

        # Set current scalar traction along x-axis (preserving vector dimension)
        self.traction.value[:] = dfx.default_scalar_type((traction, 0.0))

        # Clear both owned and ghost entries before reverse scatter accumulation
        with self.f_ext.localForm() as loc:
            loc.set(0.0)

        petsc.assemble_vector(self.f_ext, self.external_form)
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
        """
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before assembly.")

        # Clear both owned and ghost entries to avoid stale partition-boundary accumulation
        with self.f_int.localForm() as loc:
            loc.set(0.0)

        petsc.assemble_vector(self.f_int, self.internal_form)
        self.f_int.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )
        return self.f_int

    def assemble_mass_lumped(self):
        """Return the precomputed lumped mass vector."""
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before mass assembly.")
        return self.m_array

    def compute_internal_energy(self, constitutive_state, du_array=None, project_fields=False):
        """
        Compute accumulated internal energy:
            IE = integral(rho * enerintern * dx)
        """
        if not self._forms_built:
            raise RuntimeError("Call build_cached_forms(u) before energy evaluation.")

        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        num_cells = cell_map.size_local
        num_cells_with_ghosts = num_cells + cell_map.num_ghosts

        enerintern = constitutive_state["enerintern"]
        enerinelas = constitutive_state["enerinelas"]
        density = constitutive_state["density"]

        if enerintern.shape != (num_cells, self.n_qp):
            raise ValueError("Internal energy array has incorrect cell count.")
        if enerinelas.shape != (num_cells, self.n_qp):
            raise ValueError("Inelastic energy array has incorrect cell count.")
        if density.shape != (num_cells, self.n_qp):
            raise ValueError("Density array has incorrect cell count.")

        # Integrate specific internal and inelastic energies over locally owned cells
        ie_local = float(np.dot(self._cell_volumes, np.mean(density * enerintern, axis=1)))
        e_inelas_local = float(np.dot(self._cell_volumes, np.mean(density * enerinelas, axis=1)))

        # Global reductions across all MPI ranks
        ie = self.domain.comm.allreduce(ie_local, op=MPI.SUM)
        e_inelas = self.domain.comm.allreduce(e_inelas_local, op=MPI.SUM)

        # Optional field projections (only computed on output/save steps)
        if project_fields:
            self.eps_q.interpolate(self.eps_q_expression)
            n_comp = self.dim * self.dim
            n_qp = self.sigma_q.x.array.size // (num_cells_with_ghosts * n_comp)
            eps_q = self.eps_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
            eps_dg = self.eps_dg.x.array.reshape(num_cells_with_ghosts, n_comp)

            eps_dg[:num_cells, :] = np.mean(eps_q[:num_cells, :, :], axis=1)
            self.eps_dg.x.scatter_forward()

            if du_array is not None:
                self.du.x.array[:] = du_array

            self.eps_projection.interpolate(self.eps_expression)
            self.sigma_projection.interpolate(self.sigma_expression)

            return ie, e_inelas, self.sigma_projection, self.eps_projection

        return ie, e_inelas, None, None

    def _F_flat_to_3x3(self, F_flat: np.ndarray) -> np.ndarray:
        """Convert flattened deformation gradients (..., dim*dim) into 3x3 matrices (..., 3, 3)."""
        shape_prefix = F_flat.shape[:-1]
        out = np.broadcast_to(np.eye(3, dtype=np.float64), shape_prefix + (3, 3)).copy()
        mat = F_flat.reshape(shape_prefix + (self.dim, self.dim))
        out[..., : self.dim, : self.dim] = mat
        return out

    def _voigt_to_sym3x3(self, v6: np.ndarray) -> np.ndarray:
        """Convert 6-component VUMAT Voigt tensor [xx, yy, zz, xy, yz, zx] to symmetric 3x3."""
        m = np.zeros(v6.shape[:-1] + (3, 3), dtype=np.float64)
        m[..., 0, 0] = v6[..., 0]
        m[..., 1, 1] = v6[..., 1]
        m[..., 2, 2] = v6[..., 2]
        m[..., 0, 1] = m[..., 1, 0] = v6[..., 3]
        m[..., 1, 2] = m[..., 2, 1] = v6[..., 4]
        m[..., 2, 0] = m[..., 0, 2] = v6[..., 5]
        return m

    def _sym3x3_to_voigt(self, m: np.ndarray) -> np.ndarray:
        """Convert symmetric 3x3 tensor to 6-component VUMAT Voigt [xx, yy, zz, xy, yz, zx]."""
        v6 = np.zeros(m.shape[:-2] + (6,), dtype=np.float64)
        v6[..., 0] = m[..., 0, 0]
        v6[..., 1] = m[..., 1, 1]
        v6[..., 2] = m[..., 2, 2]
        v6[..., 3] = 0.5 * (m[..., 0, 1] + m[..., 1, 0])
        v6[..., 4] = 0.5 * (m[..., 1, 2] + m[..., 2, 1])
        v6[..., 5] = 0.5 * (m[..., 2, 0] + m[..., 0, 2])
        return v6

    def update_stress_with_vumat(self, dt, constitutive_state, steptime=0.0, totaltime=0.0):
        """
        Update stress at all integration points using the Fortran VUMAT.
        Supports both small-strain and Total Lagrangian finite-strain modes,
        as well as 'green_naghdi' and 'jaumann' objective stress-rate options.
        """
        cell_map = self.domain.topology.index_map(self.domain.topology.dim)
        num_cells = cell_map.size_local
        num_cells_with_ghosts = num_cells + cell_map.num_ghosts
        n_comp = self.dim * self.dim
        n_qp = self.sigma_q.x.array.size // (num_cells_with_ghosts * n_comp)

        vumat_kinematics = {}
        active_frame_3x3: Optional[np.ndarray] = None

        if self.fields.finite_strain:
            # 1. Evaluate current deformation gradient F on reference quadrature points
            self.F_q.interpolate(self.F_q_expression)
            F_all = self.F_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
            F_new = F_all[:num_cells, :, :].copy()

            # Guard against element inversion (J <= 0) on raw F before F_bar or polar decomposition
            det_F_raw = np.linalg.det(F_new.reshape(-1, self.dim, self.dim))
            check_jacobian_validity(
                det_F_raw,
                domain=self.domain,
                step=self._current_step,
                t=totaltime,
                stage="explicit_forces:F_raw",
                comm=self.domain.comm,
            )

            F_raw = F_new
            if self.f_bar:
                # Apply volumetric F-bar projection and check both J and J_bar for inversion
                F_new, J_bar = apply_f_bar(F_raw, dim=self.domain.geometry.dim)
                check_jacobian_validity(
                    J_bar,
                    domain=self.domain,
                    step=self._current_step,
                    t=totaltime,
                    stage="explicit_forces:J_bar",
                    comm=self.domain.comm,
                )

            # Initialize previous deformation gradient to identity on first step
            if "defgrad" not in constitutive_state:
                eye_flat = np.eye(self.dim, dtype=np.float64).reshape(1, 1, n_comp)
                constitutive_state["defgrad"] = np.broadcast_to(
                    eye_flat, (num_cells, n_qp, n_comp)
                ).copy()
            F_old = constitutive_state["defgrad"]

            # Polar decomposition for Green-Naghdi reference, stretch, and min principal stretch
            R_old, U_old, J_old = polar_decomposition(F_old, self.dim)
            R_new, U_new, J_new = polar_decomposition(F_new, self.dim)

            # Midpoint density from mass conservation rho = rho_0 / J (Holzapfel 2000, Ch. 4)
            J_mid = 0.5 * (J_old + J_new)
            density_current = self.material.rho / J_mid

            # Minimum principal stretch across local quadrature points for CFL scaling
            self.lambda_min_local = min_principal_stretch(U_new, self.dim)
            
            # Minimum principal stretch across local quadrature points for CFL scaling
            self.lambda_min_local = min_principal_stretch(U_new, self.dim)
            if self.dim == 2:
                u11, u12, u22 = U_new[..., 0], 0.5 * (U_new[..., 1] + U_new[..., 2]), U_new[..., 3]
                lam_cell = np.min(0.5 * (u11 + u22) - 0.5 * np.hypot(u11 - u22, 2.0 * u12), axis=1)
            else:
                eigvals = np.linalg.eigvalsh(U_new.reshape(num_cells, n_qp, 3, 3))
                lam_cell = np.min(eigvals[:, :, 0], axis=1)
            self._last_min_stretch_cell = int(np.argmin(lam_cell)) if lam_cell.size > 0 else -1

            # Default corotational strain increment (Green-Naghdi)
            straininc_voigt = corotational_strain_increment(F_old, F_new, self.dim)

            # Objective stress-rate frame and corotated strain increment dispatch
            if self.stress_rate == "jaumann":
                # Estimate incremental velocity gradient dL ≈ (F_new - F_old) * F_old^{-1} in 3x3
                F_old_3 = self._F_flat_to_3x3(F_old)
                F_new_3 = self._F_flat_to_3x3(F_new)
                dF_3 = F_new_3 - F_old_3
                dL_3 = np.einsum("...ij,...jk->...ik", dF_3, np.linalg.inv(F_old_3))
                dD_3 = 0.5 * (dL_3 + np.swapaxes(dL_3, -1, -2))
                dW_3 = 0.5 * (dL_3 - np.swapaxes(dL_3, -1, -2))

                # Initialize cumulative spin frame Q on first step and advance via midpoint Cayley map
                if self._jaumann_Q is None or self._jaumann_Q.shape != (num_cells, n_qp, 3, 3):
                    self._jaumann_Q = np.broadcast_to(
                        np.eye(3, dtype=np.float64), (num_cells, n_qp, 3, 3)
                    ).copy()
                Q_prev = self._jaumann_Q.copy()
                _, self._jaumann_Q = jaumann_step_rotation(dW_3, Q_prev)
                Q_mid = 0.5 * (Q_prev + self._jaumann_Q)

                d_eps_hat_3, active_frame_3x3 = corotate_strain_and_stress(
                    "jaumann",
                    dD_3,
                    dt=1.0,  # dD_3 already represents the step increment D * dt
                    Q_curr=self._jaumann_Q,
                    Q_mid=Q_mid,
                )
                straininc_voigt = self._sym3x3_to_voigt(d_eps_hat_3).reshape(-1, 6)

            vumat_kinematics["defgradold"] = pack_vumat_defgrad(F_old, self.dim)
            vumat_kinematics["defgradnew"] = pack_vumat_defgrad(F_new, self.dim)
            vumat_kinematics["stretchold"] = pack_vumat_stretch(U_old, self.dim)
            vumat_kinematics["stretchnew"] = pack_vumat_stretch(U_new, self.dim)
        else:
            # Small-strain kinematics: evaluate strain increment at quadrature points
            self.epsinc_q.interpolate(self.epsinc_q_expression)
            epsinc_all = self.epsinc_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
            epsinc = epsinc_all[:num_cells, :, :]

            # Map tensor components to 6-component VUMAT Voigt ordering [xx, yy, zz, xy, yz, zx]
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

        # Read and validate committed constitutive state arrays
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

        # Flatten cell and quadrature dimensions for the VUMAT bridge
        stressold_voigt = stressold.reshape(-1, 6)
        stateold_voigt = stateold.reshape(-1, self.material_model.nstatev)
        enerinternold_voigt = enerinternold.reshape(-1)
        enerinelasold_voigt = enerinelasold.reshape(-1)
        density_voigt = density_current.reshape(-1) if self.fields.finite_strain else density.reshape(-1)

        # Invoke Fortran VUMAT via bridge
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

        # Commit updated constitutive state in corotational frame
        stressold_voigt[:] = stressnew_voigt
        stateold_voigt[:] = statenew
        enerinternold_voigt[:] = enerinternnew
        enerinelasold_voigt[:] = enerinelasnew

        sigma_q_all = self.sigma_q.x.array.reshape(num_cells_with_ghosts, n_qp, n_comp)
        sigma_q = sigma_q_all[:num_cells, :, :]
        sigma_dg_all = self.sigma_dg.x.array.reshape(num_cells_with_ghosts, n_comp)
        sigma_dg = sigma_dg_all[:num_cells, :]

        if self.fields.finite_strain:
            # Commit updated deformation gradient
            F_old[:] = F_new

            # Optional linear + quadratic bulk viscosity (excluded from VUMAT state)
            if self.bulk_viscosity and dt > 0.0:
                rho_qp = constitutive_state["density"]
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

            # If using Jaumann rate, push corotated stress to spatial frame via Q first,
            # then map to the corotational_to_pk1 interface consistently
            if self.stress_rate == "jaumann" and active_frame_3x3 is not None:
                sigma_corot_3 = self._voigt_to_sym3x3(
                    stress_for_pk1.reshape(num_cells, n_qp, 6)
                )
                sigma_spatial_3 = push_forward_stress(sigma_corot_3, active_frame_3x3)
                # Pull spatial stress into polar R_new basis for PK1 conversion P = J * sigma * F^{-T}
                R_new_3 = np.broadcast_to(np.eye(3, dtype=np.float64), (num_cells, n_qp, 3, 3)).copy()
                R_mat = R_new.reshape(num_cells, n_qp, self.dim, self.dim)
                R_new_3[..., : self.dim, : self.dim] = R_mat
                sigma_in_polar_3 = np.einsum(
                    "...ji,...jk,...kl->...il", R_new_3, sigma_spatial_3, R_new_3
                )
                stress_for_pk1 = self._sym3x3_to_voigt(sigma_in_polar_3).reshape(-1, 6)

            P_new, sigma_spatial = corotational_to_pk1(
                stress_for_pk1, F_pullback, R_new, J_pullback, self.dim
            )
            sigma_q[:, :, :] = P_new
            sigma_dg[:, :] = np.mean(sigma_spatial, axis=1)
        else:
            # Small-strain path: map Voigt stress directly to quadrature and DG0 cell-average fields
            stress = stressnew_voigt.reshape(num_cells, n_qp, 6)
            voigt_to_tensor = [0, 3, 3, 1] if self.dim == 2 else [0, 3, 5, 3, 1, 4, 5, 4, 2]
            sigma_q[:, :, :] = stress[:, :, voigt_to_tensor]
            sigma_dg[:, :] = np.mean(sigma_q, axis=1)

        self.sigma_dg.x.scatter_forward()