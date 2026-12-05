"""
Quick sanity check for the Python-to-Fortran VUMAT bridge and timing hooks.

What this script does:
- Simulates 5 small time steps on 200 material evaluation points ("quadrature points")
  using a compiled Fortran material model (Johnson-Cook copper plasticity).
- Uses nblock=200 (> CHUNK=128) so the Fortran wrapper exercises multi-thread
  sub-block splitting when OpenMP threads are enabled.
- Records how much wall-clock time is spent preparing data in Python ("prep")
  versus running the compiled Fortran material routine ("fortran"), and prints the
  largest stress magnitude (in Pascals, Pa) at the end as a basic sanity check.

How to run from the repository root:
    PYTHONPATH=src OMP_NUM_THREADS=2 python benchmarks/timing_check.py
"""

import numpy as np
from materials.vumat_wrapper import (
    get_vumat_timing,
    reset_vumat_timing,
    vumat_update_block,
)

# Reset accumulated bridge timers before starting the test loop
reset_vumat_timing()

# Number of evaluation points in this block (200 > 128 triggers OpenMP chunking in Fortran)
nblock = 200
# Number of internal material state variables tracked per point (e.g., plastic strain, temperature)
nstatev = 3

# Material parameters for Johnson-Cook copper:
# [E (Pa), nu, A (Pa), B (Pa), n, C, epsdot0 (1/s), m, T_ref (K), T_melt (K), rho*cp (J/(m^3*K)), chi]
props = np.array(
    [124e9, 0.34, 90e6, 292e6, 0.31, 0.025, 1.0, 0.0, 293.0, 1356.0, 8960.0 * 383.0, 0.9],
    dtype=np.float64,
)

# Apply a small compressive strain increment (-1e-4) along the first axis (xx) at each point
straininc = np.zeros((nblock, 6), dtype=np.float64)
straininc[:, 0] = -1e-4

# Initial stresses (6 Voigt stress components: xx, yy, zz, xy, yz, zx), state variables, and energies
stressold = np.zeros((nblock, 6), dtype=np.float64)
stateold = np.zeros((nblock, nstatev), dtype=np.float64)
eint = np.zeros(nblock, dtype=np.float64)   # Specific internal energy
einel = np.zeros(nblock, dtype=np.float64)  # Specific inelastic (plastic) energy
rho = np.full(nblock, 8960.0, dtype=np.float64)  # Mass density of copper (kg/m^3)

for step in range(5):
    # Advance material stress, internal state, and energies by one time step dt = 1e-8 s
    s_new, sd_new, ei_new, ep_new = vumat_update_block(
        props=props,
        straininc=straininc,
        stressold=stressold,
        stateold=stateold,
        enerinternold=eint,
        enerinelasold=einel,
        density=rho,
        dt=1e-8,
        cmname="JC_COPPER",
        lib_path="src/materials/libvumat_jc.so",
    )
    # Copy returned buffer views before the next call overwrites reusable workspace buffers
    stressold = s_new.copy()
    stateold = sd_new.copy()
    eint = ei_new.copy()
    einel = ep_new.copy()

timing = get_vumat_timing()
print(
    f"Bridge timing summary -> Python prep: {timing['prep']:.6f} s | "
    f"Fortran compute: {timing['fortran']:.6f} s | Calls: {timing['calls']}"
)
print(
    f"Maximum stress magnitude across all {nblock} points after 5 steps: "
    f"{np.max(np.abs(s_new)):.3e} Pa"
)