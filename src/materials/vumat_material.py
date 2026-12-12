"""
Model-agnostic Python adapter for compiled Abaqus/Explicit Fortran VUMAT kernels.

Call chain and data flow during each explicit time step:
    1. ExplicitForceAssembler.update_stress_with_vumat()  [src/solvers/explicit_forces.py]
           |  Passes: quadrature-point kinematics (straininc, F_n, F_{n+1}, U_n, U_{n+1}),
           |          previous state (stressold, stateold, energies), density, and dt.
           v
    2. VUMATMaterialModel.stress_and_state_update()        [this module]
           |  Adds:   material-specific PROPS vector and CMNAME string.
           v
    3. vumat_update_block()                                [src/materials/vumat_wrapper.py]
           |  Copies: C-order NumPy arrays into persistent Fortran-order (order="F")
           |          ctypes buffers and invokes libvumat.so via C ABI.
           v
    4. vumat_pywrap() -> VUMAT()                           [vumat_pywrap.f90 -> *.f]
           |  Computes: updated Cauchy stress, state variables, and specific energies
           |            in parallel across NBLOCK quadrature points (OpenMP).
           v
    Returns (stressnew, statenew, enerinternnew, enerinelasnew) back up to
    ExplicitForceAssembler for PK1 pull-back and internal nodal force assembly.
"""


from materials.vumat_wrapper import vumat_update_block

from typing import Optional
import numpy as np


class VUMATMaterialError(RuntimeError):
    """Raised when VUMAT material parameters or returned stress/state arrays are invalid."""


def validate_vumat_configuration(
    *,
    props: Optional[np.ndarray] = None,
    nstatev: Optional[int] = None,
    rho: Optional[float] = None,
    E: Optional[float] = None,
    nu: Optional[float] = None,
) -> None:
    """
    Validate VUMAT material constants, props array, and state-variable count.
    Raises ValueError with an actionable suggestion when invalid values are detected.
    """
    # Validate optional continuum constants if supplied
    if rho is not None and (not np.isfinite(rho) or float(rho) <= 0.0):
        raise ValueError(
            f"[ABORT][vumat_material] Invalid density rho={rho}. "
            "Suggestion: set density rho > 0 before constructing the material model."
        )
    if E is not None and (not np.isfinite(E) or float(E) <= 0.0):
        raise ValueError(
            f"[ABORT][vumat_material] Invalid elastic modulus E={E}. "
            "Suggestion: set elastic modulus E > 0 before constructing the material model."
        )
    if nu is not None and (not np.isfinite(nu) or abs(float(nu)) >= 0.5):
        raise ValueError(
            f"[ABORT][vumat_material] Invalid Poisson's ratio nu={nu} (must satisfy |nu| < 0.5). "
            "Suggestion: choose nu in (-1.0, 0.5) appropriate for the constitutive model."
        )

    # Validate VUMAT material property array finiteness
    if props is not None:
        props_arr = np.asarray(props, dtype=np.float64)
        if props_arr.size > 0 and not np.all(np.isfinite(props_arr)):
            raise ValueError(
                "[ABORT][vumat_material] Non-finite (NaN/Inf) value found in VUMAT props array. "
                "Suggestion: check all material parameters/constants passed into VUMAT props."
            )

    # Validate state variable count nstatev
    if nstatev is not None and int(nstatev) < 0:
        raise ValueError(
            f"[ABORT][vumat_material] Negative nstatev={nstatev}. "
            "Suggestion: set nstatev >= 0."
        )


# Post-v0.10.0: prints offending QP index/state only when NaN/Inf triggers abort.
def check_vumat_outputs_finite(
    stress_new: Optional[np.ndarray],
    state_new: Optional[np.ndarray] = None,
    *,
    step: int = -1,
    t: float = 0.0,
    dt: Optional[float] = None,
    strain_inc: Optional[np.ndarray] = None,
    stress_old: Optional[np.ndarray] = None,
    state_old: Optional[np.ndarray] = None,
    density: Optional[np.ndarray] = None,
) -> None:
    """
    Verify that updated stress and state-variable arrays returned by VUMAT are finite.
    When non-finite entries appear, prints exact indices and local inputs for debugging.
    """
    s_arr = np.asarray(stress_new) if stress_new is not None else None
    st_arr = np.asarray(state_new) if state_new is not None else None

    bad_stress = s_arr is not None and s_arr.size > 0 and not bool(np.all(np.isfinite(s_arr)))
    bad_state = st_arr is not None and st_arr.size > 0 and not bool(np.all(np.isfinite(st_arr)))

    if bad_stress or bad_state:
        
        # Post-v0.10.0 diagnostic (added while debugging a PROPS mismatch in mwe.py
        # under mpirun): runs only on failure (zero hot-loop overhead) and prints
        # the first non-finite (QP, component) index and local state before aborting.
        # Helps catch rank-local MPI NaNs missed in serial runs, such as:
        # (1) rank-dependent NBLOCK/stack layouts exposing unwritten SDVs from
        #     PROPS/NSTATEV mismatches (as observed in mwe.py), and
        # (2) IEEE-754 floating-point non-associativity in parallel reductions.
                    
        target_name = "stressNew" if bad_stress else "stateNew"
        bad_arr = s_arr if bad_stress else st_arr
        bad_mask = ~np.isfinite(bad_arr)
        idx_tuple = np.unravel_index(int(np.flatnonzero(bad_mask)[0]), bad_arr.shape)
        row_k = idx_tuple[0]

        print(
            f"[DIAG][vumat_material] Non-finite {target_name} at index={idx_tuple}, "
            f"step={step}, t={t:.6e}, dt={dt}",
            flush=True,
        )
        print(f"  {target_name}[{row_k}] = {bad_arr[row_k]}", flush=True)
        if s_arr is not None and s_arr.shape[0] > row_k:
            print(f"  stressNew[{row_k}] = {s_arr[row_k]}", flush=True)
        if st_arr is not None and st_arr.shape[0] > row_k:
            print(f"  stateNew[{row_k}]  = {st_arr[row_k]}", flush=True)
        if strain_inc is not None and np.asarray(strain_inc).shape[0] > row_k:
            print(f"  straininc[{row_k}] = {np.asarray(strain_inc)[row_k]}", flush=True)
        if stress_old is not None and np.asarray(stress_old).shape[0] > row_k:
            print(f"  stressold[{row_k}] = {np.asarray(stress_old)[row_k]}", flush=True)
        if state_old is not None and np.asarray(state_old).shape[0] > row_k:
            print(f"  stateold[{row_k}]  = {np.asarray(state_old)[row_k]}", flush=True)
        if density is not None and np.asarray(density).size > row_k:
            print(f"  density[{row_k}]   = {np.asarray(density).ravel()[row_k]}", flush=True)

        raise VUMATMaterialError(
            f"[ABORT][vumat_material] Non-finite (NaN/Inf) entries in {target_name} "
            f"at step={step}, t={t:.3e} s. "
            "Suggestion: reduce time step / CFL, verify VUMAT subroutine parameters "
            "and strain increments, or inspect severely distorted elements."
        )




class VUMATMaterialModel:
    """
    Generic constitutive adapter bridging the DOLFINx explicit solver to any
    standard Abaqus/Explicit VUMAT subroutine.

    This class does not evaluate constitutive equations in Python or UFL.
    Its sole responsibility is to hold the VUMAT metadata (PROPS, NSTATEV,
    CMNAME) and forward quadrature-point blocks to vumat_update_block().
    """

    def __init__(
        self,
        material,
        props: np.ndarray,
        nstatev: int,
        cmname: str = "VUMAT_MAT",
        ndim: int = 2,
        lib_path: str | None = None,
    ):
        """
        Called by:
            Simulation setup scripts (e.g., scripts/explicit.py, tests, benchmarks)
            or a model-specific factory method such as from_deshpande_fleck().

        Information received:
            material : MaterialConfig
                High-level material dataclass (retains rho, E, nu for CFL/mass setup).
            props : np.ndarray, shape (nprops,)
                1D float64 array matching the exact PROPS(1:NPROPS) ordering expected
                by the compiled Fortran VUMAT.
            nstatev : int
                Number of solution-dependent state variables (SDVs) per quadrature
                point; used by ExplicitForceAssembler to size constitutive_state["statev"].
            cmname : str
                Material name forwarded as a null-terminated C string to vumat_pywrap.f90
                and converted to CHARACTER*80 CMNAME for the Fortran VUMAT.
            ndim : int
                Spatial dimension of the finite element mesh (2 for 2D plane strain, 3 for 3D).
        """
        
        self.material = material

        # Ensure PROPS is a contiguous 1D float64 vector for zero-copy ctypes passing
        self.props = np.ascontiguousarray(props, dtype=np.float64)
        self.nstatev = int(nstatev)
        self.cmname = str(cmname)
        self.ndim = int(ndim)

        # The Fortran VUMAT bridge always invokes VUMAT in 3D Voigt convention:
        # 3 direct + 3 shear components = [xx, yy, zz, xy, yz, zx]
        self.ndim_voigt = 6
        self.nshr = 3
        
        self.lib_path = lib_path
        
        # Validate material properties, continuum parameters, and nstatev during model setup
        validate_vumat_configuration(
            props=getattr(self, "props", None),
            nstatev=getattr(self, "nstatev", None),
            rho=getattr(material, "rho", None) if material is not None else None,
            E=getattr(material, "E", None) if material is not None else None,
            nu=getattr(material, "nu", None) if material is not None else None,
        )

    @classmethod
    def from_deshpande_fleck(cls, material, ndim: int = 2) -> "VUMATMaterialModel":         # Returns a configured VUMATMaterialModel instance.
        """
        Factory constructor for the Deshpande-Fleck / Peric viscoplastic crushable
        foam VUMAT (src/materials/vumat_df.f).

        Called by:
            Driver scripts, benchmarks, and unit tests using the crushable foam model.

        Information exchanged:
            Reads named scalar fields from MaterialConfig and packs them into the
            17-element PROPS array expected by vumat_df.f, setting nstatev=24 and
            cmname="AL_FOAM". Returns a configured VUMATMaterialModel instance.
        """
        props = np.array(
            [
                material.E,          # PROPS(1)  : Young's modulus E
                material.nu,         # PROPS(2)  : Elastic Poisson's ratio nu
                
                material.plas_pr,    # PROPS(3)  : Plastic Poisson's ratio nu_p
                material.alfa,       # PROPS(4)  : Deshpande-Fleck shape factor alpha
                material.beta,       # PROPS(5)  : Hardening/flow scaling parameter beta
                
                material.rate_mu,    # PROPS(6)  : Peric viscosity parameter mu
                material.rate_eta,   # PROPS(7)  : Peric rate-sensitivity exponent eta
                
                material.var_a,      # PROPS(8)  : Hardening constant A
                material.var_b,      # PROPS(9)  : Hardening constant B
                material.var_d,      # PROPS(10) : Hardening constant D
                material.var_e,      # PROPS(11) : Hardening constant E
                material.var_p,      # PROPS(12) : Hardening exponent p
                
                material.c1,         # PROPS(13) : Auxiliary hardening constant c1
                material.c2,         # PROPS(14) : Auxiliary hardening constant c2
                material.c3,         # PROPS(15) : Auxiliary hardening constant c3
                material.c4,         # PROPS(16) : Auxiliary hardening constant c4
                material.c0,         # PROPS(17) : Initial yield stress / constant c0
            ],
            dtype=np.float64,
        )
        return cls(
            material=material,
            props=props,
            nstatev=24,
            cmname="AL_FOAM",
            ndim=ndim,
        )

    @classmethod
    def from_johnson_cook(
        cls,
        material,
        E: float = 124.0e9,
        nu: float = 0.34,
        A: float = 90.0e6,
        B: float = 292.0e6,
        n: float = 0.31,
        C: float = 0.025,
        epsdot0: float = 1.0,
        m: float = 0.0,
        T_ref: float = 293.0,
        T_melt: float = 1356.0,
        cp: float = 383.0,
        chi: float = 0.9,
        ndim: int = 3,
        lib_path: str | None = None,
    ) -> "VUMATMaterialModel":
        """Factory for isothermal (m=0) or adiabatic (m>0) Johnson-Cook J2 plasticity (vumat_jc.f)."""
        import os

        if lib_path is None:
            lib_path = os.path.join(os.path.dirname(__file__), "libvumat_jc.so")
        if m > 0.0:
            props = np.array(
                [E, nu, A, B, n, C, epsdot0, m, T_ref, T_melt, material.rho * cp, chi],
                dtype=np.float64,
            )
            nstatev = 3
        else:
            props = np.array([E, nu, A, B, n, C, epsdot0], dtype=np.float64)
            nstatev = 2
        return cls(
            material=material,
            props=props,
            nstatev=nstatev,
            cmname="JC_COPPER",
            ndim=ndim,
            lib_path=lib_path,
        )
        
    @classmethod
    def from_neo_hookean(
        cls,
        material,
        E: float = 17.0e6,
        nu: float = 0.45,
        ndim: int = 3,
        lib_path: str | None = None,
    ) -> "VUMATMaterialModel":
        """Factory for compressible Neo-Hookean hyperelasticity (vumat_nh.f)."""
        import os

        if lib_path is None:
            lib_path = os.path.join(os.path.dirname(__file__), "libvumat_nh.so")
        props = np.array([E, nu], dtype=np.float64)
        return cls(
            material=material,
            props=props,
            nstatev=1,
            cmname="NEO_HOOKEAN",
            ndim=ndim,
            lib_path=lib_path,
        )
    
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
        stretchnew=None,
        defgradnew=None,
        fieldold=None,
        relspininc=None,
    ):
        """
        Forward one block of NBLOCK quadrature points to the compiled Fortran VUMAT.

        Called by:
            ExplicitForceAssembler.update_stress_with_vumat() once per explicit time step.

        Information received from ExplicitForceAssembler:
            straininc_voigt : (nblock, 4 or 6)
                Incremental strain (small-strain d_eps or Green-Naghdi co-rotational d_eps_hat).
            stressold_voigt : (nblock, 4 or 6)
                Cauchy stress at t_n (in the co-rotational frame when finite_strain=True).
            stateold        : (nblock, nstatev)
                Solution-dependent state variables at t_n.
            enerinternold   : (nblock,)
                Specific internal energy at t_n.
            enerinelasold   : (nblock,)
                Specific inelastic dissipation at t_n.
            density         : (nblock,)
                Material density at each quadrature point (rho_0 or current midpoint rho_0/J_mid).
            dt, steptime, totaltime : float
                Current time increment and step/total simulation times.
            defgradold, defgradnew  : (nblock, 9), optional
                Deformation gradients F_n and F_{n+1} packed in Abaqus 3D VUMAT order.
            stretchold, stretchnew  : (nblock, 6), optional
                Right stretch tensors U_n and U_{n+1} packed in Abaqus 3D VUMAT order.
            coordmp, tempold, fieldold, relspininc : optional
                Additional Abaqus VUMAT input fields (zero-filled in wrapper if omitted).

        Information sent to vumat_wrapper.vumat_update_block():
            All arguments above, augmented with self.props and self.cmname.

        Information returned to ExplicitForceAssembler:
            stressnew_voigt : (nblock, 6)       Updated Cauchy stress at t_{n+1}.
            statenew        : (nblock, nstatev) Updated state variables at t_{n+1}.
            enerinternnew   : (nblock,)         Updated specific internal energy at t_{n+1}.
            enerinelasnew   : (nblock,)         Updated specific inelastic energy at t_{n+1}.
            (Note: returned arrays are views into persistent buffers owned by vumat_wrapper;
             ExplicitForceAssembler copies them into constitutive_state before the next step.)
        """
        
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
            cmname=self.cmname,
            coordmp=coordmp,
            tempold=tempold,
            stretchold=stretchold,
            defgradold=defgradold,
            stretchnew=stretchnew,
            defgradnew=defgradnew,
            fieldold=fieldold,
            relspininc=relspininc,
            lib_path=self.lib_path,
        )

        # Guard against non-finite stress or state variables returned by the Fortran VUMAT
        check_vumat_outputs_finite(
            stressnew_voigt,
            statenew,
            step=-1,
            t=float(totaltime),
        )
        return stressnew_voigt, statenew, enerinternnew, enerinelasnew

