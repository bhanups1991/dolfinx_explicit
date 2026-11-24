# ---
# block 5: stress update (Fortran VUMAT-based)
# ---
import numpy as np
import ufl

from materials.base import BaseMaterialModel
# Import the VUMAT wrapper function
# Adjust the import path and function name to match the actual wrapper
from materials.vumat_wrapper import vumat_update_block


class SmallStrainDFModel(BaseMaterialModel):
    """
    Small-strain Deshpande-Fleck (DF) foam model implemented via a
    compiled Fortran VUMAT.

    This class does NOT implement the constitutive logic in Python/UFL.
    It only:
      - Stores material parameters in the layout expected by the VUMAT.
      - Provides a method to call the VUMAT for a block of integration points.
      - Manages state variables consistent with the VUMAT.

    The actual stress update (elastic predictor, plastic correction, etc.)
    is done in the Fortran VUMAT.
    """

    def __init__(self, material):
        """
        Parameters
        ----------
        material : MaterialConfig or similar
            Object containing material parameters (E, nu, sigma_pl, DF params, etc.).
        """
        super().__init__(material)

        # Store raw material config for reference
        self.material = material

        # ------------------------------------------------------------------
        # Build the PROPS array expected by the VUMAT.
        # Adjust this to match the VUMAT's PROPS ordering exactly.
        # ------------------------------------------------------------------
        # Example (adapt to the actual VUMAT):
        # PROPS(1)  = RATE_MU
        # PROPS(2)  = RATE_ETA
        # PROPS(3)  = ALFA
        # PROPS(4)  = BETA
        # PROPS(5)  = ELAS_MOD
        # PROPS(6)  = VAR_A
        # ...
        # PROPS(13) = ELAS_PR
        # ------------------------------------------------------------------
        self.props = np.array(
            [
                material.elas_mod,                  # PROPS(1)
                material.elas_pr,                   # PROPS(2)
                material.plas_pr,                   # PROPS(3)
                material.alfa,                      # PROPS(4)
                material.beta,                      # PROPS(5)
                material.rate_mu,                   # PROPS(6)
                material.rate_eta,                  # PROPS(7)
                
                material.var_a,                     # PROPS(8)
                material.var_b,                     # PROPS(9)
                material.var_d,                     # PROPS(10)
                material.var_e,                     # PROPS(11)
                material.var_p,                     # PROPS(12)
                
                material.c1,                        # PROPS(13)
                material.c2,                        # PROPS(14)
                material.c3,                        # PROPS(15)
                material.c4,                        # PROPS(16)
                material.c0                         # PROPS(17)
                # add more if the VUMAT uses them
            ],
            dtype=np.float64,
        )

        # Number of state variables per integration point (must match VUMAT)
        # From the VUMAT: STATENEW(K,1..4) = YIELD_STRESS, YIELD_SLOPE, DG, EHAT
        self.nstatev = 24  # Adjust to match the VUMAT's number of state variables

        # # Voigt dimension settings (adapt if we  support 3D later)
        # # For 2D plane strain: ndir=3 (xx, yy, zz), nshr=1 (xy) → 4 components
        # self.ndim_voigt = 4  # [ε_xx, ε_yy, ε_zz, γ_xy]
        # self.nshr = 1
        # self.ndim = 2  # spatial dimension of the mesh

        # use this code because vumat is written for 3D, it expects and return the full 6 components of stress and strain in voigt notation
        self.ndim_voigt = 6
        self.nshr = 3
        self.ndim = 2  # spatial dimension of the mesh

    def stress_and_state_update(
            self,
            straininc_voigt,
            stressold_voigt,
            stateold,
            enerinternold,
            enerinelasold,
            density,
            dt,
            steptime=0.0,
            totaltime=0.0,
            coordmp=None,
            tempold=None,
            stretchold=None,
            defgradold=None,
            defgradnew=None,
            stretchnew=None,
            fieldold=None,
            relspininc=None,
        ):
        """
        Update stress and state for a block of integration points using
        the compiled Fortran VUMAT.

        Parameters
        ----------
        straininc_voigt : (npts, ndim_voigt) array
            Strain increment in Voigt notation.
        stressold_voigt : (npts, ndim_voigt) array
            Stress at the beginning of the step in Voigt notation.
        stateold : (npts, nstatev) array
            State variables at the beginning of the step.
        density : (npts,) array
            Density at each integration point.
        dt : float
            Time increment.
        steptime, totaltime : float, optional
            Step time and total time (passed to VUMAT).
        coordmp, tempold, stretchold, defgradold, fieldold, relspininc : arrays or None
            Optional fields if the VUMAT uses them.

        Returns
        -------
        stressnew_voigt : (npts, ndim_voigt) array
            Updated stress in Voigt notation.
        statenew : (npts, nstatev) array
            Updated state variables.
        enerinternnew : (npts,) array
            Updated internal energy (if we track it).
        enerinelasnew : (npts,) array
            Updated inelastic energy (if we track it).
        """
        # Call the Fortran VUMAT wrapper
        stressnew_voigt, statenew, enerinternnew, enerinelasnew = vumat_update_block(
                                                                                    props=self.props,
                                                                                    straininc=straininc_voigt,
                                                                                    stressold=stressold_voigt,
                                                                                    stateold=stateold,
                                                                                    enerinternold=enerinternold,
                                                                                    enerinelasold=enerinelasold,
                                                                                    density=density,
                                                                                    dt=dt,
                                                                                    steptime=steptime,
                                                                                    totaltime=totaltime,
                                                                                    coordmp=coordmp,
                                                                                    tempold=tempold,
                                                                                    stretchold=stretchold,
                                                                                    defgradold=defgradold,
                                                                                    stretchnew=stretchnew,
                                                                                    defgradnew=defgradnew,
                                                                                    fieldold=fieldold,
                                                                                    relspininc=relspininc,
                                                                                )

        return stressnew_voigt, statenew, enerinternnew, enerinelasnew

    def stress(self, strain, state):
        """
        UFL-based stress (kept for backward compatibility / debugging only).

        This method is NOT used for the actual VUMAT-based simulation.
        It simply returns an elastic trial stress as a placeholder.
        For the real simulation, use stress_and_state_update(...) instead.
        """
        # Keep a simple elastic placeholder so old UFL-based code still runs.
        dim = strain.ufl_shape[0]
        I = ufl.Identity(dim)

        # Use stored elastic constants from material (or recompute from E, nu)
        E = self.material.E
        nu = self.material.nu
        G = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))

        eps_dev = strain - ufl.tr(strain) / dim * I
        eps_vol = ufl.tr(strain)
        sigma_trial = 2.0 * G * eps_dev + K * eps_vol * I

        return sigma_trial

    def update_state(self, strain, state, dt):
        """
        UFL-based state update (placeholder; not used in VUMAT-based runs).

        For the real simulation, state is updated inside stress_and_state_update
        via the Fortran VUMAT.
        """
        if "ep_bar" not in state:
            state["ep_bar"] = 0.0
        return state