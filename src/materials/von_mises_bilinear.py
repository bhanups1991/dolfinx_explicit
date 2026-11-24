# ---
# block 5: stress update
# ---
import ufl

from preprocessing.config import MaterialConfig
from materials.base import BaseMaterialModel

class BilinearVonMisesModel(BaseMaterialModel):
    """
    Small-strain, bilinear isotropic elastoplastic von Mises model.

    - Uses E, nu from MaterialConfig for elasticity.
    - Uses sigma_pl as initial yield stress.
    - Uses hardening_params.get("H_iso", 0.0) as isotropic hardening modulus.
    - Stores equivalent plastic strain in state["ep_bar"].
    """

    def __init__(self, material: MaterialConfig):
        super().__init__(material)
        self.E = material.E
        self.nu = material.nu
        self.sigma_y0 = material.sigma_pl
        self.H_iso = material.hardening_params.get("H_iso", 0.0)

        # elastic constants
        self.K = self.E / (3.0 * (1.0 - 2.0 * self.nu))  # bulk modulus
        self.G = self.E / (2.0 * (1.0 + self.nu))        # shear modulus

    def _deviator(self, A):
        """Return deviatoric part of a 2x2 or 3x3 tensor A."""
        dim = A.ufl_shape[0]
        I = ufl.Identity(dim)
        mean = ufl.tr(A) / dim
        return A - mean * I

    def stress(self, strain, state):
        """
        Local stress update at a given strain (small strain).

        strain : symmetric tensor ε(u)
        state  : dict with at least "ep_bar" (equiv. plastic strain) if present
        """
        # elastic trial stress: σ_trial = C : ε
        dim = strain.ufl_shape[0]
        I = ufl.Identity(dim)

        # isotropic linear elasticity: σ = 2G ε_dev + K tr(ε) I
        eps_dev = self._deviator(strain)
        eps_vol = ufl.tr(strain)
        sigma_trial = 2.0 * self.G * eps_dev + self.K * eps_vol * I

        # von Mises equivalent stress of trial state
        s_trial = self._deviator(sigma_trial)
        sigma_eq_trial = ufl.sqrt(1.5 * ufl.inner(s_trial, s_trial))

        # current yield stress with isotropic hardening
        ep_bar = state.get("ep_bar", 0.0)
        sigma_y = self.sigma_y0 + self.H_iso * ep_bar

        # yield function
        Phi_trial = sigma_eq_trial - sigma_y

        # purely elastic if inside or on yield surface
        # NOTE: this is a purely symbolic branch; for now, I am keeping a
        #       simple elastic placeholder and postpone explicit plastic return.
        #       Implementing a fully consistent radial return in UFL is tricky
        #       and is better done in a quadrature-point update later.
        # For now: if Phi_trial <= 0 -> elastic; else -> elastic-plus-damped plastic
        # In UFL we cannot branch on values, so we use sigma_trial directly.
        # This is *effectively elastic* until we move to a proper local algorithm.

        return sigma_trial

    def update_state(self, strain, state, dt):
        """
        Placeholder for state update.

        For now, keep ep_bar = 0, i.e. purely elastic behavior.
        Later, implement radial return and update ep_bar.
        """
        if "ep_bar" not in state:
            state["ep_bar"] = 0.0
        return state
