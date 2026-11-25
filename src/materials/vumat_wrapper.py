"""
Low-level ctypes bridge between Python/NumPy and compiled Fortran VUMAT libraries.

Call chain and data flow during each explicit time step:
1. VUMATMaterialModel.stress_and_state_update()        [src/materials/vumat_material.py]
           |  Passes: C-order NumPy arrays (straininc, stressold, stateold, energies,
           |          density, optional finite-strain tensors), props, cmname, dt,
           |          and optional lib_path.
           v
2. vumat_update_block()                                [this module]
           |  Looks up (or allocates once) a persistent _VUMATWorkspace keyed by
           |  (nblock, nstatev, fieldv) and retrieves the cached ctypes.CDLL for
           |  lib_path (defaulting to libvumat.so). Copies inputs in-place into
           |  pre-allocated Fortran-contiguous (column-major, order="F") buffers
           |  and updates ctypes scalar wrappers.
           v
3. _get_lib(lib_path).vumat_pywrap(...)                [src/materials/vumat_pywrap.f90]
           |  Receives raw C pointers via Fortran iso_c_binding, converts cmname
           |  from a C string to CHARACTER*80, and dispatches NBLOCK across OpenMP
           |  threads in Abaqus-style sub-blocks (CHUNK = 128) to VUMAT.
           v
4. VUMAT(...)                                          [e.g., vumat_df.f, vumat_jc.f]
           |  Integrates constitutive equations across each sub-block and writes
           |  results into the pre-allocated output buffers.
           v
    Returns views into the workspace output buffers (stressnew, statenew,
    enerinternnew, enerinelasnew) back to VUMATMaterialModel -> ExplicitForceAssembler.
"""

import ctypes
import os
import time

import numpy as np

# ---------------------------------------------------------------------------
# Shared library loading and C-ABI type declarations
# ---------------------------------------------------------------------------
# Default compiled VUMAT library (compiled from vumat_pywrap.f90 + user VUMAT .f
# with -fdefault-real-8 -fdefault-double-8 so Fortran REAL matches numpy.float64).
_DEFAULT_LIB_PATH = os.path.join(os.path.dirname(__file__), "libvumat.so")
_LIBS: dict[str, ctypes.CDLL] = {}

wp = np.float64

# Pointer types matching Fortran iso_c_binding arguments in vumat_pywrap.f90:
# - 2D arrays must be F_CONTIGUOUS (column-major) to match Fortran's memory layout.
# - 1D vectors have identical C and Fortran layouts, so C_CONTIGUOUS suffices.
_int_ptr = ctypes.POINTER(ctypes.c_int)
_double_ptr = ctypes.POINTER(ctypes.c_double)
_f64_array = np.ctypeslib.ndpointer(dtype=wp, flags="F_CONTIGUOUS")
_f64_vector = np.ctypeslib.ndpointer(dtype=wp, flags="C_CONTIGUOUS")

# Exact argument signature of vumat_pywrap() in src/materials/vumat_pywrap.f90.
# Any mismatch in order, mutability, or contiguity is caught here before entering Fortran.
_VUMAT_ARGTYPES = [
    _int_ptr, _int_ptr, _int_ptr, _int_ptr, _int_ptr, _int_ptr, _int_ptr,  # nblock..lanneal
    _double_ptr, _double_ptr, _double_ptr, ctypes.c_char_p,                # steptime, totaltime, dt, cmname
    _f64_array, _f64_vector, _f64_vector, _f64_vector,                     # coordmp, charlength, props, density
    _f64_array, _f64_array, _f64_vector, _f64_array, _f64_array,           # straininc, relspininc, tempold, stretchold, defgradold
    _f64_array, _f64_array, _f64_array, _f64_vector, _f64_vector,          # fieldold, stressold, stateold, enerinternold, enerinelasold
    _f64_vector, _f64_array, _f64_array, _f64_array,                       # tempnew, stretchnew, defgradnew, fieldnew
    _f64_array, _f64_array, _f64_vector, _f64_vector,                      # stressnew, statenew, enerinternnew, enerinelasnew
]


def _get_lib(lib_path: str | None = None) -> ctypes.CDLL:
    """
    Load (once) and cache a compiled VUMAT shared library with C-ABI argtypes bound.

    Allows multiple distinct VUMAT .so libraries (e.g., libvumat.so and libvumat_jc.so)
    to coexist in the same Python session without reloading on every time step.
    """
    path = os.path.abspath(lib_path or _DEFAULT_LIB_PATH)
    lib = _LIBS.get(path)
    if lib is None:
        lib = ctypes.CDLL(path)
        lib.vumat_pywrap.argtypes = _VUMAT_ARGTYPES
        lib.vumat_pywrap.restype = None
        _LIBS[path] = lib
    return lib


class _VUMATWorkspace:
    """
    Persistent Fortran-contiguous scratch buffers for zero-allocation VUMAT calls.

    Created by:
        vumat_update_block() on the first call for a given (nblock, nstatev, fieldv) tuple,
        then cached in _WORKSPACES and reused on every subsequent time step.

    Purpose:
        Eliminates per-step NumPy heap allocations and garbage-collection overhead
        across thousands of explicit time steps. All 2D arrays are allocated once
        with order="F" so Fortran reads and writes them directly without transposing.
    """

    def __init__(self, nblock: int, nstatev: int, fieldv: int):
        # VUMAT is always invoked in 3D Abaqus convention:
        #   ndir = 3 (xx, yy, zz), nshr = 3 (xy, yz, zx)
        #   nstress = 6, ndefgrad = 9
        ndir, nshr = 3, 3
        nstress = ndir + nshr
        ndefgrad = ndir + 2 * nshr

        # Persistent ctypes scalar boxes passed by reference (ctypes.byref) to Fortran
        self.nblock_c = ctypes.c_int(nblock)
        self.ndir_c = ctypes.c_int(ndir)
        self.nshr_c = ctypes.c_int(nshr)
        self.nstatev_c = ctypes.c_int(nstatev)
        self.nfieldv_c = ctypes.c_int(fieldv)
        self.nprops_c = ctypes.c_int(0)
        self.lanneal_c = ctypes.c_int(0)
        self.steptime_c = ctypes.c_double(0.0)
        self.totaltime_c = ctypes.c_double(0.0)
        self.dt_c = ctypes.c_double(0.0)

        # Persistent Fortran-ordered input buffers (read by Fortran VUMAT).
        # Optional fields default to physically valid baselines (zeros, or I for F).
        self.coordmp = np.zeros((nblock, 3), dtype=wp, order="F")
        self.charlength = np.ones(nblock, dtype=wp)
        self.density = np.empty(nblock, dtype=wp)
        self.straininc = np.zeros((nblock, nstress), dtype=wp, order="F")
        self.relspininc = np.zeros((nblock, nshr), dtype=wp, order="F")
        self.tempold = np.zeros(nblock, dtype=wp)
        self.stretchold = np.zeros((nblock, nstress), dtype=wp, order="F")
        self.defgradold = np.zeros((nblock, ndefgrad), dtype=wp, order="F")
        self.defgradold[:, :3] = 1.0  # Identity F_11 = F_22 = F_33 = 1
        self.fieldold = np.zeros((nblock, fieldv), dtype=wp, order="F")
        self.stressold = np.zeros((nblock, nstress), dtype=wp, order="F")
        self.stateold = np.empty((nblock, nstatev), dtype=wp, order="F")
        self.enerinternold = np.empty(nblock, dtype=wp)
        self.enerinelasold = np.empty(nblock, dtype=wp)

        # Persistent Fortran-ordered updated-kinematics and output buffers
        # (stressnew, statenew, enerinternnew, enerinelasnew are written by Fortran VUMAT).
        self.tempnew = np.zeros(nblock, dtype=wp)
        self.stretchnew = np.zeros((nblock, nstress), dtype=wp, order="F")
        self.defgradnew = np.zeros((nblock, ndefgrad), dtype=wp, order="F")
        self.defgradnew[:, :3] = 1.0  # Identity F_11 = F_22 = F_33 = 1
        self.fieldnew = np.zeros((nblock, fieldv), dtype=wp, order="F")
        self.stressnew = np.empty((nblock, nstress), dtype=wp, order="F")
        self.statenew = np.empty((nblock, nstatev), dtype=wp, order="F")
        self.enerinternnew = np.empty(nblock, dtype=wp)
        self.enerinelasnew = np.empty(nblock, dtype=wp)


# Module-level cache of workspaces keyed by (nblock, nstatev, fieldv)
_WORKSPACES: dict[tuple[int, int, int], _VUMATWorkspace] = {}

# Lightweight wall-clock profiler separating Python buffer prep from Fortran compute
_TIMING = {"prep": 0.0, "fortran": 0.0, "calls": 0}


def reset_vumat_timing() -> None:
    """Reset accumulated bridge-overhead and Fortran-compute timers (called by benchmarks)."""
    _TIMING["prep"] = 0.0
    _TIMING["fortran"] = 0.0
    _TIMING["calls"] = 0


def get_vumat_timing() -> dict[str, float | int]:
    """Return a snapshot of accumulated {'prep', 'fortran', 'calls'} timing metrics."""
    return dict(_TIMING)


def _fill_six_components(src: np.ndarray, dst: np.ndarray, name: str) -> None:
    """
    Copy a 4- or 6-component Voigt array into a 6-component Fortran-ordered buffer.

    Called by:
        vumat_update_block() for straininc and stressold.

    Information exchanged:
        Reads src (nblock, 4 or 6) and writes in-place into dst (nblock, 6, order="F").
        For 2D plane-strain 4-component inputs [xx, yy, zz, xy], pads [yz, zx] with 0.0.
    """
    ncols = src.shape[1]
    if ncols == 6:
        np.copyto(dst, src)
    elif ncols == 4:
        dst[:, :4] = src
        dst[:, 4:] = 0.0
    else:
        raise ValueError(f"{name} must have 4 or 6 components; received {ncols}")


def vumat_update_block(
    props: np.ndarray,
    straininc: np.ndarray,
    stressold: np.ndarray,
    stateold: np.ndarray,
    enerinternold: np.ndarray,
    enerinelasold: np.ndarray,
    density: np.ndarray,
    dt: float,
    steptime: float = 0.0,
    totaltime: float = 0.0,
    cmname: str = "AL_FOAM",
    coordmp: np.ndarray | None = None,
    tempold: np.ndarray | None = None,
    stretchold: np.ndarray | None = None,
    defgradold: np.ndarray | None = None,
    fieldold: np.ndarray | None = None,
    relspininc: np.ndarray | None = None,
    stretchnew: np.ndarray | None = None,
    defgradnew: np.ndarray | None = None,
    fieldv: int = 0,
    lib_path: str | None = None,
):
    """
    Invoke a compiled 3D Fortran VUMAT for a block of NBLOCK quadrature points
    using persistent zero-copy buffers.

    Called by:
        VUMATMaterialModel.stress_and_state_update() [src/materials/vumat_material.py].

    Information received:
        Mandatory state/kinematics at t_n:
            props, straininc, stressold, stateold, enerinternold, enerinelasold,
            density, dt, steptime, totaltime, cmname.
        Optional finite-strain / auxiliary fields:
            defgradold, defgradnew, stretchold, stretchnew, coordmp, tempold,
            fieldold, relspininc, fieldv, lib_path.

    Information sent to Fortran (_get_lib(lib_path).vumat_pywrap -> VUMAT):
        Pointers to all persistent Fortran-contiguous arrays in _VUMATWorkspace,
        plus scalar arguments by reference and cmname as a null-terminated ASCII string.

    Information returned to VUMATMaterialModel:
        (ws.stressnew, ws.statenew, ws.enerinternnew, ws.enerinelasnew)
        NOTE: These are direct views into the persistent workspace buffers and will
        be overwritten on the next call to vumat_update_block(); the caller
        (ExplicitForceAssembler) copies them into constitutive_state immediately.
    """
    t0 = time.perf_counter()

    straininc_in = np.asarray(straininc, dtype=wp)
    stateold_in = np.asarray(stateold, dtype=wp)
    stressold_in = np.asarray(stressold, dtype=wp)
    props_vec = np.ascontiguousarray(props, dtype=wp).reshape(-1)

    nblock = straininc_in.shape[0]
    nstatev = stateold_in.shape[1]

    # Fetch or initialize the persistent workspace for this block size
    key = (nblock, nstatev, fieldv)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _VUMATWorkspace(nblock, nstatev, fieldv)
        _WORKSPACES[key] = ws

    # Copy mandatory inputs in-place into persistent Fortran-contiguous buffers
    _fill_six_components(straininc_in, ws.straininc, "straininc")
    _fill_six_components(stressold_in, ws.stressold, "stressold")
    np.copyto(ws.stateold, stateold_in)
    np.copyto(ws.density, np.asarray(density, dtype=wp).reshape(-1))
    np.copyto(ws.enerinternold, np.asarray(enerinternold, dtype=wp).reshape(-1))
    np.copyto(ws.enerinelasold, np.asarray(enerinelasold, dtype=wp).reshape(-1))

    # Copy optional inputs only when provided by the caller (e.g., finite_strain=True)
    if coordmp is not None:
        np.copyto(ws.coordmp, coordmp)
    if tempold is not None:
        np.copyto(ws.tempold, np.asarray(tempold, dtype=wp).reshape(-1))
    if stretchold is not None:
        np.copyto(ws.stretchold, stretchold)
    if defgradold is not None:
        np.copyto(ws.defgradold, defgradold)
    if fieldold is not None and fieldv > 0:
        np.copyto(ws.fieldold, fieldold)
    if relspininc is not None:
        np.copyto(ws.relspininc, relspininc)
    if stretchnew is not None:
        np.copyto(ws.stretchnew, stretchnew)
    if defgradnew is not None:
        np.copyto(ws.defgradnew, defgradnew)

    # Update mutable ctypes scalars in-place (no new scalar object allocations)
    ws.nprops_c.value = props_vec.size
    ws.steptime_c.value = float(steptime)
    ws.totaltime_c.value = float(totaltime)
    ws.dt_c.value = float(dt)
    cmname_c = ctypes.c_char_p(cmname.encode("ascii"))

    lib = _get_lib(lib_path)

    t1 = time.perf_counter()

    # Cross the Python -> C -> Fortran boundary into vumat_pywrap.f90 -> VUMAT
    lib.vumat_pywrap(
        ctypes.byref(ws.nblock_c),
        ctypes.byref(ws.ndir_c),
        ctypes.byref(ws.nshr_c),
        ctypes.byref(ws.nstatev_c),
        ctypes.byref(ws.nfieldv_c),
        ctypes.byref(ws.nprops_c),
        ctypes.byref(ws.lanneal_c),
        ctypes.byref(ws.steptime_c),
        ctypes.byref(ws.totaltime_c),
        ctypes.byref(ws.dt_c),
        cmname_c,
        ws.coordmp,
        ws.charlength,
        props_vec,
        ws.density,
        ws.straininc,
        ws.relspininc,
        ws.tempold,
        ws.stretchold,
        ws.defgradold,
        ws.fieldold,
        ws.stressold,
        ws.stateold,
        ws.enerinternold,
        ws.enerinelasold,
        ws.tempnew,
        ws.stretchnew,
        ws.defgradnew,
        ws.fieldnew,
        ws.stressnew,
        ws.statenew,
        ws.enerinternnew,
        ws.enerinelasnew,
    )

    t2 = time.perf_counter()
    _TIMING["prep"] += t1 - t0
    _TIMING["fortran"] += t2 - t1
    _TIMING["calls"] += 1

    return (
        ws.stressnew,
        ws.statenew,
        ws.enerinternnew,
        ws.enerinelasnew,
    )