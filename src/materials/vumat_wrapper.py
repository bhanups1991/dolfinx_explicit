import ctypes
import os
import time

import numpy as np


# ---------------------------------------------------------------------------
# Load shared library
# ---------------------------------------------------------------------------

_lib_path = os.path.join(os.path.dirname(__file__), "libvumat.so")
_lib = ctypes.CDLL(_lib_path)

wp = np.float64


# ---------------------------------------------------------------------------
# ctypes declarations
# ---------------------------------------------------------------------------

_int_ptr = ctypes.POINTER(ctypes.c_int)
_double_ptr = ctypes.POINTER(ctypes.c_double)

# Arrays with two or more dimensions must be Fortran-contiguous because the
# arrays are consumed by Fortran.
_f64_array = np.ctypeslib.ndpointer(
    dtype=wp,
    flags="F_CONTIGUOUS",
)

# One-dimensional arrays have identical C and Fortran memory ordering.
_f64_vector = np.ctypeslib.ndpointer(
    dtype=wp,
    flags="C_CONTIGUOUS",
)


# ---------------------------------------------------------------------------
# Fortran wrapper signature
# ---------------------------------------------------------------------------

_lib.vumat_pywrap.argtypes = [
    _int_ptr,        # nblock
    _int_ptr,        # ndir
    _int_ptr,        # nshr
    _int_ptr,        # nstatev
    _int_ptr,        # nfieldv
    _int_ptr,        # nprops
    _int_ptr,        # lanneal
    _double_ptr,     # steptime
    _double_ptr,     # totaltime
    _double_ptr,     # dt
    ctypes.c_char_p, # cmname

    _f64_array,      # coordmp
    _f64_vector,     # charlength
    _f64_vector,     # props
    _f64_vector,     # density
    _f64_array,      # straininc
    _f64_array,      # relspininc
    _f64_vector,     # tempold
    _f64_array,      # stretchold
    _f64_array,      # defgradold
    _f64_array,      # fieldold
    _f64_array,      # stressold
    _f64_array,      # stateold
    _f64_vector,     # enerinternold
    _f64_vector,     # enerinelasold
    _f64_vector,     # tempnew
    _f64_array,      # stretchnew
    _f64_array,      # defgradnew
    _f64_array,      # fieldnew
    _f64_array,      # stressnew
    _f64_array,      # statenew
    _f64_vector,     # enerinternnew
    _f64_vector,     # enerinelasnew
]

_lib.vumat_pywrap.restype = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_fortran_array(value, expected_shape=None):
    array = np.asarray(value, dtype=wp)

    if expected_shape is not None and array.shape != expected_shape:
        raise ValueError(
            f"Expected shape {expected_shape}, received {array.shape}"
        )

    return np.asfortranarray(array, dtype=wp)


def _as_vector(value, expected_length=None):
    array = np.ascontiguousarray(
        np.asarray(value, dtype=wp).reshape(-1)
    )

    if expected_length is not None and array.size != expected_length:
        raise ValueError(
            f"Expected vector length {expected_length}, "
            f"received {array.size}"
        )

    return array


def _expand_to_six_components(array, nblock, name):
    """
    Convert either four- or six-component input to six-component Voigt form.

    Component order:
        0: xx
        1: yy
        2: zz
        3: xy
        4: yz
        5: zx

    Four-component input is interpreted as:
        [xx, yy, zz, xy]

    The yz and zx components are set to zero.
    """
    array = np.asarray(array, dtype=wp)

    if array.ndim != 2 or array.shape[0] != nblock:
        raise ValueError(
            f"{name} must have shape (nblock, 4) or (nblock, 6); "
            f"received {array.shape}"
        )

    ncomponents = array.shape[1]

    if ncomponents == 6:
        return np.asfortranarray(array, dtype=wp)

    if ncomponents != 4:
        raise ValueError(
            f"{name} must have 4 or 6 components; "
            f"received {ncomponents}"
        )

    expanded = np.zeros(
        (nblock, 6),
        dtype=wp,
        order="F",
    )

    # Four-component plane-strain layout:
    # [xx, yy, zz, xy]
    expanded[:, 0] = array[:, 0]
    expanded[:, 1] = array[:, 1]
    expanded[:, 2] = array[:, 2]
    expanded[:, 3] = array[:, 3]

    # expanded[:, 4] = yz = 0
    # expanded[:, 5] = zx = 0

    return expanded


# ---------------------------------------------------------------------------
# VUMAT block update
# ---------------------------------------------------------------------------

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
    coordmp: np.ndarray | None = None,
    tempold: np.ndarray | None = None,
    stretchold: np.ndarray | None = None,
    defgradold: np.ndarray | None = None,
    fieldold: np.ndarray | None = None,
    relspininc: np.ndarray | None = None,
    stretchnew: np.ndarray | None = None,
    defgradnew: np.ndarray | None = None,
    fieldv: int = 0,
):
    """
    Call the 3D Fortran VUMAT.

    The VUMAT is always called with:

        NDIR = 3
        NSHR = 3

    Six-component Voigt order:

        [xx, yy, zz, xy, yz, zx]

    Four-component input is accepted for compatibility with the existing
    2D plane-strain code.

    A lightweight profiler separates:

        1. Input preparation
        2. Output allocation
        3. ctypes/scalar setup
        4. Actual Fortran VUMAT call
    """

    # =======================================================================
    # PROFILER
    # =======================================================================

    profile_start = time.perf_counter()

    # -----------------------------------------------------------------------
    # Fixed 3D VUMAT dimensions
    # -----------------------------------------------------------------------

    ndir = 3
    nshr = 3
    nstress = ndir + nshr
    ndefgrad = ndir + 2 * nshr

    straininc_input = np.asarray(straininc, dtype=wp)

    if straininc_input.ndim != 2:
        raise ValueError(
            f"straininc must be two-dimensional; "
            f"received shape {straininc_input.shape}"
        )

    nblock = straininc_input.shape[0]

    if nblock == 0:
        raise ValueError("straininc must contain at least one block point")

    # -----------------------------------------------------------------------
    # Basic input arrays
    # -----------------------------------------------------------------------

    props = _as_vector(props)
    density = _as_vector(density, nblock)

    stateold_input = np.asarray(stateold, dtype=wp)

    if stateold_input.ndim != 2:
        raise ValueError(
            f"stateold must be two-dimensional; "
            f"received shape {stateold_input.shape}"
        )

    if stateold_input.shape[0] != nblock:
        raise ValueError(
            f"stateold first dimension must be {nblock}; "
            f"received {stateold_input.shape[0]}"
        )

    nstatev = stateold_input.shape[1]
    nprops = props.size
    lanneal = 0

    # -----------------------------------------------------------------------
    # Expand all constitutive arrays to 3D six-component form
    # -----------------------------------------------------------------------

    straininc = _expand_to_six_components(
        straininc_input,
        nblock,
        "straininc",
    )

    stressold = _expand_to_six_components(
        stressold,
        nblock,
        "stressold",
    )

    stateold = np.asfortranarray(
        stateold_input,
        dtype=wp,
    )

    # -----------------------------------------------------------------------
    # Optional input arrays
    # -----------------------------------------------------------------------

    if coordmp is None:
        coordmp = np.zeros(
            (nblock, 3),
            dtype=wp,
            order="F",
        )
    else:
        coordmp = np.asarray(
            coordmp,
            dtype=wp,
        )

        if coordmp.ndim != 2 or coordmp.shape[0] != nblock:
            raise ValueError(
                f"coordmp must have shape (nblock, ncoord); "
                f"received {coordmp.shape}"
            )

        coordmp = np.asfortranarray(
            coordmp,
            dtype=wp,
        )

    if tempold is None:
        tempold = np.zeros(
            nblock,
            dtype=wp,
        )
    else:
        tempold = _as_vector(
            tempold,
            nblock,
        )

    if stretchold is None:
        stretchold = np.zeros(
            (nblock, nstress),
            dtype=wp,
            order="F",
        )
    else:
        stretchold = _as_fortran_array(
            stretchold,
            (nblock, nstress),
        )

    if defgradold is None:
        defgradold = np.zeros(
            (nblock, ndefgrad),
            dtype=wp,
            order="F",
        )

        defgradold[:, 0] = 1.0
        defgradold[:, 1] = 1.0
        defgradold[:, 2] = 1.0

    else:
        defgradold = _as_fortran_array(
            defgradold,
            (nblock, ndefgrad),
        )

    if fieldv < 0:
        raise ValueError(
            f"fieldv must be nonnegative; received {fieldv}"
        )

    if fieldold is None:
        fieldold = np.zeros(
            (nblock, fieldv),
            dtype=wp,
            order="F",
        )
    else:
        fieldold = np.asarray(
            fieldold,
            dtype=wp,
        )

        if fieldold.shape != (nblock, fieldv):
            raise ValueError(
                f"fieldold must have shape {(nblock, fieldv)}; "
                f"received {fieldold.shape}"
            )

        fieldold = np.asfortranarray(
            fieldold,
            dtype=wp,
        )

    if relspininc is None:
        relspininc = np.zeros(
            (nblock, nshr),
            dtype=wp,
            order="F",
        )
    else:
        relspininc = _as_fortran_array(
            relspininc,
            (nblock, nshr),
        )

    # -----------------------------------------------------------------------
    # End of input preparation
    # -----------------------------------------------------------------------

    input_time = time.perf_counter() - profile_start

    # =======================================================================
    # Output arrays
    # =======================================================================

    output_start = time.perf_counter()

    stressnew = np.zeros(
        (nblock, nstress),
        dtype=wp,
        order="F",
    )

    statenew = np.zeros(
        (nblock, nstatev),
        dtype=wp,
        order="F",
    )

    tempnew = np.zeros(
        nblock,
        dtype=wp,
    )

    if stretchnew is None:
        stretchnew = np.zeros((nblock, nstress), dtype=wp, order="F")
    else:
        stretchnew = _as_fortran_array(stretchnew, expected_shape=(nblock, nstress))

    if defgradnew is None:
        defgradnew = np.array(defgradold, copy=True, order="F")
    else:
        defgradnew = _as_fortran_array(defgradnew, expected_shape=(nblock, ndefgrad))
    fieldnew = np.zeros(
        (nblock, fieldv),
        dtype=wp,
        order="F",
    )

    enerinternnew = np.zeros(nblock, dtype=wp)
    enerinelasnew = np.zeros(nblock, dtype=wp)

    # -----------------------------------------------------------------------
    # Additional arrays
    # -----------------------------------------------------------------------

    charlength = np.ones(
        nblock,
        dtype=wp,
    )

    enerinternold = _as_vector(enerinternold, nblock)
    enerinelasold = _as_vector(enerinelasold, nblock)

    output_time = time.perf_counter() - output_start

    # =======================================================================
    # ctypes/scalar setup
    # =======================================================================

    ctypes_start = time.perf_counter()

    nblock_c = ctypes.c_int(nblock)
    ndir_c = ctypes.c_int(ndir)
    nshr_c = ctypes.c_int(nshr)
    nstatev_c = ctypes.c_int(nstatev)
    nfieldv_c = ctypes.c_int(fieldv)
    nprops_c = ctypes.c_int(nprops)
    lanneal_c = ctypes.c_int(lanneal)

    steptime_c = ctypes.c_double(float(steptime))
    totaltime_c = ctypes.c_double(float(totaltime))
    dt_c = ctypes.c_double(float(dt))

    # The Fortran declaration is:
    # character(kind=c_char) :: cmname(*)
    cmname = ctypes.c_char_p(b"AL_FOAM")

    ctypes_time = time.perf_counter() - ctypes_start

    # =======================================================================
    # Actual Fortran VUMAT call
    # =======================================================================

    fortran_start = time.perf_counter()

    _lib.vumat_pywrap(
        ctypes.byref(nblock_c),
        ctypes.byref(ndir_c),
        ctypes.byref(nshr_c),
        ctypes.byref(nstatev_c),
        ctypes.byref(nfieldv_c),
        ctypes.byref(nprops_c),
        ctypes.byref(lanneal_c),
        ctypes.byref(steptime_c),
        ctypes.byref(totaltime_c),
        ctypes.byref(dt_c),
        cmname,

        coordmp,
        charlength,
        props,
        density,
        straininc,
        relspininc,
        tempold,
        stretchold,
        defgradold,
        fieldold,
        stressold,
        stateold,
        enerinternold,
        enerinelasold,
        tempnew,
        stretchnew,
        defgradnew,
        fieldnew,
        stressnew,
        statenew,
        enerinternnew,
        enerinelasnew,
    )

    fortran_time = time.perf_counter() - fortran_start

    # =======================================================================
    # Accumulate profiler results
    # =======================================================================

    if not hasattr(vumat_update_block, "_timing"):
        vumat_update_block._timing = {
            "input": 0.0,
            "output": 0.0,
            "ctypes": 0.0,
            "fortran": 0.0,
            "calls": 0,
        }

    timing = vumat_update_block._timing

    timing["input"] += input_time
    timing["output"] += output_time
    timing["ctypes"] += ctypes_time
    timing["fortran"] += fortran_time
    timing["calls"] += 1

    # Print once at the end of the expected 10,000-call run.
    if timing["calls"] == 10000:
        total = (
            timing["input"]
            + timing["output"]
            + timing["ctypes"]
            + timing["fortran"]
        )

        print(
            "\n"
            "============================================================\n"
            "VUMAT WRAPPER PROFILER\n"
            "============================================================\n"
            f"Calls              : {timing['calls']}\n"
            f"Input preparation  : {timing['input']:.6f} s "
            f"({100.0 * timing['input'] / total:.1f}%)\n"
            f"Output allocation  : {timing['output']:.6f} s "
            f"({100.0 * timing['output'] / total:.1f}%)\n"
            f"ctypes setup       : {timing['ctypes']:.6f} s "
            f"({100.0 * timing['ctypes'] / total:.1f}%)\n"
            f"Fortran VUMAT      : {timing['fortran']:.6f} s "
            f"({100.0 * timing['fortran'] / total:.1f}%)\n"
            f"Measured total     : {total:.6f} s\n"
            "============================================================\n"
        )

    return (
        stressnew,
        statenew,
        enerinternnew,
        enerinelasnew,
    )