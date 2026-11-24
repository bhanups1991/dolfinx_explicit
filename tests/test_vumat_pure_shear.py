import sys
from pathlib import Path

import numpy as np

# Add src to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from materials.vumat_wrapper import vumat_update_block


# ---------------------------------------------------------
# Material parameters: same values as explicit.py
# ---------------------------------------------------------

E = 71.4e6
nu = 0.18
rho = 204.0

props = np.array([
    E, nu, 0.0, 2.12, 2.12,
    0.01, 0.001,
    3.444e6, 0.511e6, 0.05, 20.0, 1.5,
    8.668, -14.21, 13.3, -3.453, 3.602
], dtype=np.float64)


# ---------------------------------------------------------
# Initial state: one integration point
# ---------------------------------------------------------

nstatev = 24

stress_old = np.zeros((1, 6))
state_old = np.zeros((1, nstatev))

energy_old = np.zeros(1)
inelastic_energy_old = np.zeros(1)

density = np.array([rho])


# ---------------------------------------------------------
# Pure shear strain increment
# Voigt order: [xx, yy, zz, xy, yz, zx]
# IMPORTANT: xy is tensorial shear strain
# ---------------------------------------------------------

gamma_xy_tensorial = 1.0e-5

strain_inc = np.zeros((1, 6))
strain_inc[0, 3] = gamma_xy_tensorial

dt = 1.0e-8


# ---------------------------------------------------------
# VUMAT update
# ---------------------------------------------------------

stress_new, state_new, energy_new, inelastic_energy_new = (
    vumat_update_block(
        props=props,
        straininc=strain_inc,
        stressold=stress_old,
        stateold=state_old,
        enerinternold=energy_old,
        enerinelasold=inelastic_energy_old,
        density=density,
        dt=dt,
    )
)


# ---------------------------------------------------------
# Analytical elastic predictions
# ---------------------------------------------------------

G = E / (2.0 * (1.0 + nu))

tau_expected = 2.0 * G * gamma_xy_tensorial

# Volumetric elastic energy increment
energy_vol_expected = 2.0 * G * gamma_xy_tensorial**2

# VUMAT returns specific internal energy (energy per unit mass)
energy_specific_expected = energy_vol_expected / rho

tau_computed = stress_new[0, 3]
energy_computed = energy_new[0] - energy_old[0]


# ---------------------------------------------------------
# Report
# ---------------------------------------------------------

print("\nPURE-SHEAR VUMAT VERIFICATION")
print("-----------------------------------")

print(f"Shear modulus             : {G:.6e} Pa")
print(f"Applied tensorial strain  : {gamma_xy_tensorial:.6e}")

print(f"\nExpected shear stress     : {tau_expected:.6e} Pa")
print(f"Computed shear stress     : {tau_computed:.6e} Pa")

print(f"\nExpected specific energy  : {energy_specific_expected:.6e} J/kg")
print(f"Computed specific energy  : {energy_computed:.6e} J/kg")

stress_error = abs(tau_computed - tau_expected) / abs(tau_expected)
energy_error = abs(energy_computed - energy_specific_expected) / abs(
    energy_specific_expected
)

print(f"\nRelative stress error     : {stress_error:.6e}")
print(f"Relative energy error     : {energy_error:.6e}")

assert np.isclose(tau_computed, tau_expected, rtol=1e-5), \
    "Shear stress verification FAILED"

assert np.isclose(
    energy_computed, energy_specific_expected, rtol=1e-5
), "Internal energy verification FAILED"

print("\nPASS: Pure-shear elastic verification.")