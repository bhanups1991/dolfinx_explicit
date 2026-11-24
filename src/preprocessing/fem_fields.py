# ---
# block 4: function spaces, kinematics, strain measures
# ---
import ufl
from dolfinx import fem


class FieldBuilder:
    def __init__(self, domain, element_degree: int = 1, finite_strain: bool = False):
        """
        Builds function spaces for displacement and provides strain operators. 
        Choosing 2D vector displacement space, CG1 (continuous lagrange with degree 1 polynomials for shape functions).
        Can be changed later if required.
        finite_strain=False  -> small-strain (infinitesimal) kinematics.
        finite_strain=True   -> placeholder; weak form must be adjusted separately.
        """
        self.domain = domain
        self.finite_strain = finite_strain
        self.element_degree = element_degree

    def build(self):
        """Creates the function space and associated test/trial functions."""
        # 2-component vector Lagrange space for plane strain
        V = fem.functionspace(self.domain, ("Lagrange", self.element_degree, (2,)))
        self.V = V              # store for later use (e.g. in force assembler)
        u = fem.Function(V, name="u")
        v = ufl.TestFunction(V)
        du = ufl.TrialFunction(V)
        return V, u, v, du
    
    def eps(self, w):
        """
        Strain operator applied to a generic vector field w.
        - For small strain: eps = sym(grad w).
        - For finite strain: placeholder; actual residual must be derived separately.
        """
        if not self.finite_strain:
            # Small-strain (infinitesimal) kinematics
            return ufl.sym(ufl.grad(w))
        else:
            # Placeholder for Green–Lagrange strain; do not use in weak form yet
            dim = self.domain.geometry.dim
            I = ufl.Identity(dim)
            F = I + ufl.grad(w)
            E = 0.5 * (F.T * F - I)
            raise NotImplementedError(
                "Finite-strain residual needs a consistent formulation; "
                "do not use eps() with finite_strain=True yet."
            )
            # return E  # only when finite-strain weak form is implemented
        
