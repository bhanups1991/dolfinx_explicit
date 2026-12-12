# ---
# 2D Finite-Strain Kinematics
# ---
"""
Vectorized 2D plane-strain finite-strain kinematics for Total Lagrangian
explicit dynamics with Abaqus VUMAT (Green-Naghdi co-rotational frame).

References:
- Belytschko, T. et al. (2014). Nonlinear Finite Elements for Continua and Structures (2nd ed.). Wiley.
- Holzapfel, G. A. (2000). Nonlinear Solid Mechanics. Wiley.
- Hughes, T. J. R., & Winget, J. (1980). IJNME, 15(12), 1862-1867.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple
import numpy as np
from mpi4py import MPI

StressRateMode = Literal["green_naghdi", "jaumann"]


class ElementInversionError(RuntimeError):
    """Raised when an element or quadrature point inverts (J <= 0 or det(F_bar) <= 0)."""


def _cell_centroids_ref(domain, cell_indices: np.ndarray) -> np.ndarray:
    """Return reference coordinates (N, gdim) for local cell indices."""
    idx = np.asarray(cell_indices, dtype=np.int32)
    if idx.size == 0:
        return np.empty((0, domain.geometry.dim), dtype=np.float64)
    # DOLFINx cell midpoint from geometry DOFs
    coords = domain.geometry.x
    dofmap = domain.geometry.dofmap
    gdim = domain.geometry.dim
    out = np.zeros((idx.size, gdim), dtype=np.float64)
    for k, c in enumerate(idx):
        gdofs = np.asarray(dofmap[int(c)], dtype=np.int32).ravel()
        if gdofs.size > 0:
            out[k] = coords[gdofs, :gdim].mean(axis=0)
    return out


def check_jacobian_validity(
    det_j: np.ndarray,
    *,
    domain=None,
    cell_ids: Optional[np.ndarray] = None,
    step: int = -1,
    t: float = 0.0,
    stage: str = "F",
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """MPI-safe check for non-positive Jacobians (det <= 0); aborts with local cell & coords."""
    local_bad = int(np.any(~np.isfinite(det_j) | (det_j <= 0.0)))
    global_bad = int(comm.allreduce(local_bad, op=MPI.LOR))
    if not global_bad:
        return

    msg_parts = [f"[ABORT][kinematics:{stage}] Element inversion/non-finite Jacobian at step={step}, t={t:.3e} s."]
    if local_bad:
        bad_mask = ~np.isfinite(det_j) | (det_j <= 0.0)
        flat_idx = int(np.flatnonzero(bad_mask)[0])
        bad_val = float(det_j.ravel()[flat_idx])
        if cell_ids is not None and len(cell_ids) > flat_idx:
            c_id = int(cell_ids[flat_idx])
        elif det_j.ndim >= 2 and det_j.shape[-1] > 0:
            c_id = flat_idx // int(det_j.shape[-1])
        else:
            c_id = flat_idx

        if domain is not None:
            n_loc_cells = int(domain.topology.index_map(domain.topology.dim).size_local)
            if n_loc_cells <= 0:
                c_id = -1
            elif c_id >= n_loc_cells:
                c_id = 0

        loc_str = f"rank={comm.rank}, cell={c_id}, det={bad_val:.3e}"
        if domain is not None and c_id >= 0:
            pts = _cell_centroids_ref(domain, np.array([c_id], dtype=np.int32))
            if pts.shape[0] > 0:
                xyz = ", ".join(f"{v:.3e}" for v in pts[0])
                loc_str += f", x_ref=({xyz})"
        msg_parts.append(loc_str)

    # Broadcast first offending rank's message so rank 0 always prints a complete diagnostic
    origin = comm.allreduce(comm.rank if local_bad else comm.size, op=MPI.MIN)
    detail = comm.bcast(msg_parts[-1] if comm.rank == origin else "", root=origin)
    raise ElementInversionError(
        f"{msg_parts[0]} {detail} "
        "Suggestion: reduce CFL (e.g., 0.3-0.5), enable/increase bulk viscosity, "
        "or inspect high-distortion cells/boundary conditions."
    )

def polar_decomposition_2d(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Closed-form vectorized polar decomposition F = R @ U for 2D plane strain.

    Parameters
    ----------
    F : ndarray, shape (..., 4)
        Flattened 2x2 deformation gradient [F11, F12, F21, F22].

    Returns
    -------
    R : ndarray, shape (..., 4)
        Rotation tensor [R11, R12, R21, R22].
    U : ndarray, shape (..., 4)
        Symmetric right stretch tensor [U11, U12, U21, U22].
    J : ndarray, shape (...,)
        Jacobian determinant det(F).
    """
    F11, F12, F21, F22 = F[..., 0], F[..., 1], F[..., 2], F[..., 3]
    J = F11 * F22 - F12 * F21

    a = F11 + F22
    b = F21 - F12
    r = np.hypot(a, b)
    c = a / r
    s = b / r

    R = np.empty_like(F)
    R[..., 0] = c
    R[..., 1] = -s
    R[..., 2] = s
    R[..., 3] = c

    # U = R^T @ F
    U = np.empty_like(F)
    U[..., 0] = c * F11 + s * F21
    U[..., 1] = c * F12 + s * F22
    U[..., 2] = -s * F11 + c * F21
    U[..., 3] = -s * F12 + c * F22
    return R, U, J


def corotational_strain_increment_2d(
    F_old: np.ndarray, F_new: np.ndarray
) -> np.ndarray:
    """
    Compute Green-Naghdi co-rotational strain increment (Hughes & Winget, 1980)
    in 6-component Abaqus VUMAT Voigt order [xx, yy, zz, xy, yz, zx]
    (tensorial shear strain).
    """
    F_mid = 0.5 * (F_old + F_new)
    dF = F_new - F_old

    # Invert F_mid analytically (2x2)
    m11, m12, m21, m22 = F_mid[..., 0], F_mid[..., 1], F_mid[..., 2], F_mid[..., 3]
    det_mid = m11 * m22 - m12 * m21
    inv_det = 1.0 / det_mid

    # G = dF @ F_mid^{-1}
    d11, d12, d21, d22 = dF[..., 0], dF[..., 1], dF[..., 2], dF[..., 3]
    G11 = (d11 * m22 - d12 * m21) * inv_det
    G12 = (-d11 * m12 + d12 * m11) * inv_det
    G21 = (d21 * m22 - d22 * m21) * inv_det
    G22 = (-d21 * m12 + d22 * m11) * inv_det

    # Symmetric rate-of-deformation increment: dd = 0.5 * (G + G^T)
    dd11 = G11
    dd22 = G22
    dd12 = 0.5 * (G12 + G21)

    # Midpoint rotation R_mid from polar decomposition of F_mid
    R_mid, _, _ = polar_decomposition_2d(F_mid)
    c = R_mid[..., 0]
    s = R_mid[..., 2]

    # Pull back: d_eps_hat = R_mid^T @ dd @ R_mid
    c2 = c * c
    s2 = s * s
    cs = c * s

    deps_xx = c2 * dd11 + 2.0 * cs * dd12 + s2 * dd22
    deps_yy = s2 * dd11 - 2.0 * cs * dd12 + c2 * dd22
    deps_xy = -cs * dd11 + (c2 - s2) * dd12 + cs * dd22

    npts = int(np.prod(F_old.shape[:-1]))
    straininc = np.zeros((npts, 6), dtype=np.float64)
    straininc[:, 0] = deps_xx.reshape(-1)
    straininc[:, 1] = deps_yy.reshape(-1)
    straininc[:, 3] = deps_xy.reshape(-1)
    return straininc


def pack_vumat_defgrad_2d(F: np.ndarray) -> np.ndarray:
    """
    Pack 2D deformation gradient [F11, F12, F21, F22] into 3D Abaqus VUMAT
    9-component order: [F11, F22, F33, F12, F23, F31, F21, F32, F13].
    """
    F_flat = F.reshape(-1, 4)
    out = np.zeros((F_flat.shape[0], 9), dtype=np.float64)
    out[:, 0] = F_flat[:, 0]  # F11
    out[:, 1] = F_flat[:, 3]  # F22
    out[:, 2] = 1.0           # F33 (plane strain)
    out[:, 3] = F_flat[:, 1]  # F12
    out[:, 6] = F_flat[:, 2]  # F21
    return out


def pack_vumat_stretch_2d(U: np.ndarray) -> np.ndarray:
    """
    Pack 2D symmetric stretch [U11, U12, U21, U22] into 3D Abaqus VUMAT
    6-component order: [U11, U22, U33, U12, U23, U31].
    """
    U_flat = U.reshape(-1, 4)
    out = np.zeros((U_flat.shape[0], 6), dtype=np.float64)
    out[:, 0] = U_flat[:, 0]                          # U11
    out[:, 1] = U_flat[:, 3]                          # U22
    out[:, 2] = 1.0                                   # U33 (plane strain)
    out[:, 3] = 0.5 * (U_flat[:, 1] + U_flat[:, 2])   # U12
    return out


def corotational_to_pk1_2d(
    stress_hat_voigt: np.ndarray, F_new: np.ndarray, R_new: np.ndarray, J_new: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Push forward co-rotational Cauchy stress to spatial Cauchy stress
    (sigma = R @ sigma_hat @ R^T) and pull back to 2D First Piola-Kirchhoff
    stress (P = J * sigma @ F^{-T}).

    Returns
    -------
    P : ndarray, shape (..., 4)
        Flattened 2x2 PK1 stress [P11, P12, P21, P22] for int(P : grad0(v) dV0).
    sigma_spatial : ndarray, shape (..., 4)
        Flattened 2x2 spatial Cauchy stress [s11, s12, s21, s22].
    """
    orig_shape = F_new.shape[:-1]
    s_hat = stress_hat_voigt.reshape(*orig_shape, 6)
    sh11 = s_hat[..., 0]
    sh22 = s_hat[..., 1]
    sh12 = s_hat[..., 3]

    c = R_new[..., 0]
    s = R_new[..., 2]
    c2 = c * c
    s2 = s * s
    cs = c * s

    # Spatial Cauchy stress: sigma = R @ sigma_hat @ R^T
    sig11 = c2 * sh11 - 2.0 * cs * sh12 + s2 * sh22
    sig22 = s2 * sh11 + 2.0 * cs * sh12 + c2 * sh22
    sig12 = cs * sh11 + (c2 - s2) * sh12 - cs * sh22

    sigma_spatial = np.empty_like(F_new)
    sigma_spatial[..., 0] = sig11
    sigma_spatial[..., 1] = sig12
    sigma_spatial[..., 2] = sig12
    sigma_spatial[..., 3] = sig22
    
    # P = J_new * sigma @ F_new^{-T}; for 2x2, det(F_new) * F_new^{-T} = [[F22, -F21], [-F12, F11]]
    F11, F12, F21, F22 = F_new[..., 0], F_new[..., 1], F_new[..., 2], F_new[..., 3]

    # Post-v0.10.0 fix: apply scale = J_new / det(F_new) to the 2x2 cofactor
    # [[F22, -F21], [-F12, F11]] so 2D matches 3D P = J_new * sigma @ F_new^{-T}
    # identically (previously 2D ignored J_new; scale == 1 when J_new == det(F_new)).
    scale = J_new / (F11 * F22 - F12 * F21)

    P = np.empty_like(F_new)
    P[..., 0] = scale * (sig11 * F22 - sig12 * F12)
    P[..., 1] = scale * (-sig11 * F21 + sig12 * F11)
    P[..., 2] = scale * (sig12 * F22 - sig22 * F12)
    P[..., 3] = scale * (-sig12 * F21 + sig22 * F11)
    return P, sigma_spatial


# ----------------------------------------------------------------------------

# ---
# 3D Finite-Strain Kinematics (Batched SVD Polar Decomposition + Green-Naghdi)
# ---

def polar_decomposition_3d(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized 3D polar decomposition F = R @ U via batched SVD.

    Parameters
    ----------
    F : ndarray, shape (..., 9)
        Flattened row-major 3x3 deformation gradient.

    Returns
    -------
    R : ndarray, shape (..., 9)
        Proper orthogonal rotation tensor (det(R) = +1).
    U : ndarray, shape (..., 9)
        Symmetric positive-definite right stretch tensor.
    J : ndarray, shape (...,)
        Jacobian determinant det(F).
    """
    orig_shape = F.shape[:-1]
    F_mat = F.reshape(*orig_shape, 3, 3)

    W, s, Vt = np.linalg.svd(F_mat)
    R_mat = W @ Vt

    # Enforce det(R) = +1 in case of reflection
    det_R = np.linalg.det(R_mat)
    if np.any(det_R < 0.0):
        W = W.copy()
        s = s.copy()
        mask = det_R < 0.0
        W[mask, :, -1] *= -1.0
        s[mask, -1] *= -1.0
        R_mat = W @ Vt

    # U = V @ diag(s) @ V^T
    U_mat = np.swapaxes(Vt, -1, -2) @ (s[..., :, None] * Vt)
    J = np.linalg.det(F_mat)

    return R_mat.reshape(*orig_shape, 9), U_mat.reshape(*orig_shape, 9), J


def corotational_strain_increment_3d(
    F_old: np.ndarray, F_new: np.ndarray
) -> np.ndarray:
    """
    3D Green-Naghdi co-rotational strain increment (Hughes & Winget, 1980)
    in 6-component Abaqus VUMAT Voigt order [xx, yy, zz, xy, yz, zx]
    (tensorial shear strain).
    """
    orig_shape = F_old.shape[:-1]
    F_mid = 0.5 * (F_old + F_new)
    F_mid_mat = F_mid.reshape(*orig_shape, 3, 3)
    dF_mat = (F_new - F_old).reshape(*orig_shape, 3, 3)

    # Spatial velocity-gradient increment: G = dF @ F_mid^{-1}
    G = dF_mat @ np.linalg.inv(F_mid_mat)
    dd = 0.5 * (G + np.swapaxes(G, -1, -2))

    # Midpoint rotation R_mid and pull-back: d_eps_hat = R_mid^T @ dd @ R_mid
    R_mid, _, _ = polar_decomposition_3d(F_mid)
    R_mid_mat = R_mid.reshape(*orig_shape, 3, 3)
    deps_hat = np.swapaxes(R_mid_mat, -1, -2) @ dd @ R_mid_mat

    npts = int(np.prod(orig_shape))
    deps_flat = deps_hat.reshape(npts, 3, 3)
    straininc = np.empty((npts, 6), dtype=np.float64)
    straininc[:, 0] = deps_flat[:, 0, 0]  # xx
    straininc[:, 1] = deps_flat[:, 1, 1]  # yy
    straininc[:, 2] = deps_flat[:, 2, 2]  # zz
    straininc[:, 3] = deps_flat[:, 0, 1]  # xy
    straininc[:, 4] = deps_flat[:, 1, 2]  # yz
    straininc[:, 5] = deps_flat[:, 2, 0]  # zx
    return straininc


def pack_vumat_defgrad_3d(F: np.ndarray) -> np.ndarray:
    """
    Pack row-major 3x3 F into 3D Abaqus VUMAT 9-component order:
    [F11, F22, F33, F12, F23, F31, F21, F32, F13].
    """
    F_flat = F.reshape(-1, 9)
    out = np.empty((F_flat.shape[0], 9), dtype=np.float64)
    out[:, 0] = F_flat[:, 0]  # F11
    out[:, 1] = F_flat[:, 4]  # F22
    out[:, 2] = F_flat[:, 8]  # F33
    out[:, 3] = F_flat[:, 1]  # F12
    out[:, 4] = F_flat[:, 5]  # F23
    out[:, 5] = F_flat[:, 6]  # F31
    out[:, 6] = F_flat[:, 3]  # F21
    out[:, 7] = F_flat[:, 7]  # F32
    out[:, 8] = F_flat[:, 2]  # F13
    return out


def pack_vumat_stretch_3d(U: np.ndarray) -> np.ndarray:
    """
    Pack row-major symmetric 3x3 U into 3D Abaqus VUMAT 6-component order:
    [U11, U22, U33, U12, U23, U31].
    """
    U_flat = U.reshape(-1, 9)
    out = np.empty((U_flat.shape[0], 6), dtype=np.float64)
    out[:, 0] = U_flat[:, 0]                          # U11
    out[:, 1] = U_flat[:, 4]                          # U22
    out[:, 2] = U_flat[:, 8]                          # U33
    out[:, 3] = 0.5 * (U_flat[:, 1] + U_flat[:, 3])   # U12
    out[:, 4] = 0.5 * (U_flat[:, 5] + U_flat[:, 7])   # U23
    out[:, 5] = 0.5 * (U_flat[:, 6] + U_flat[:, 2])   # U31
    return out


def corotational_to_pk1_3d(
    stress_hat_voigt: np.ndarray, F_new: np.ndarray, R_new: np.ndarray, J_new: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Push forward 3D co-rotational Cauchy stress (sigma = R @ sigma_hat @ R^T)
    and pull back to 3D First Piola-Kirchhoff stress (P = J * sigma @ F^{-T}).
    """
    orig_shape = F_new.shape[:-1]
    s_hat = stress_hat_voigt.reshape(*orig_shape, 6)

    s_mat = np.empty((*orig_shape, 3, 3), dtype=np.float64)
    s_mat[..., 0, 0] = s_hat[..., 0]
    s_mat[..., 1, 1] = s_hat[..., 1]
    s_mat[..., 2, 2] = s_hat[..., 2]
    s_mat[..., 0, 1] = s_mat[..., 1, 0] = s_hat[..., 3]
    s_mat[..., 1, 2] = s_mat[..., 2, 1] = s_hat[..., 4]
    s_mat[..., 2, 0] = s_mat[..., 0, 2] = s_hat[..., 5]

    R_mat = R_new.reshape(*orig_shape, 3, 3)
    F_mat = F_new.reshape(*orig_shape, 3, 3)

    sigma_mat = R_mat @ s_mat @ np.swapaxes(R_mat, -1, -2)
    F_inv_T = np.swapaxes(np.linalg.inv(F_mat), -1, -2)
    P_mat = J_new[..., None, None] * (sigma_mat @ F_inv_T)

    return P_mat.reshape(*orig_shape, 9), sigma_mat.reshape(*orig_shape, 9)


# ---
# Dimension-Dispatching Helpers (2D / 3D)
# ---

def polar_decomposition(F: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return polar_decomposition_2d(F) if dim == 2 else polar_decomposition_3d(F)


def corotational_strain_increment(F_old: np.ndarray, F_new: np.ndarray, dim: int) -> np.ndarray:
    return corotational_strain_increment_2d(F_old, F_new) if dim == 2 else corotational_strain_increment_3d(F_old, F_new)


def pack_vumat_defgrad(F: np.ndarray, dim: int) -> np.ndarray:
    return pack_vumat_defgrad_2d(F) if dim == 2 else pack_vumat_defgrad_3d(F)


def pack_vumat_stretch(U: np.ndarray, dim: int) -> np.ndarray:
    return pack_vumat_stretch_2d(U) if dim == 2 else pack_vumat_stretch_3d(U)


def corotational_to_pk1(
    stress_hat_voigt: np.ndarray, F_new: np.ndarray, R_new: np.ndarray, J_new: np.ndarray, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    if dim == 2:
        return corotational_to_pk1_2d(stress_hat_voigt, F_new, R_new, J_new)
    return corotational_to_pk1_3d(stress_hat_voigt, F_new, R_new, J_new)


def min_principal_stretch(U: np.ndarray, dim: int) -> float:
    """Return global minimum principal stretch lambda_min across all quadrature points."""
    if dim == 2:
        u11, u12, u22 = U[..., 0], 0.5 * (U[..., 1] + U[..., 2]), U[..., 3]
        lam_min = 0.5 * (u11 + u22) - 0.5 * np.hypot(u11 - u22, 2.0 * u12)
        return float(np.min(lam_min))
    U_mat = U.reshape(-1, 3, 3)
    eigvals = np.linalg.eigvalsh(U_mat)
    return float(np.min(eigvals[:, 0]))

def apply_f_bar(
    F_flat: np.ndarray,
    dim: int = 3,
    domain=None,
    cell_ids=None,
    step=-1,
    t=0.0,
    comm=MPI.COMM_WORLD,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply cell-wise F-bar projection (de Souza Neto et al., 1996) to eliminate
    volumetric locking in nearly incompressible Hex8/Quad4 elements.

    Parameters
    ----------
    F_flat : ndarray, shape (n_cells, n_qp, dim*dim)
    dim    : int (2 or 3)

    Returns
    -------
    F_bar_flat : ndarray, shape (n_cells, n_qp, dim*dim)
    J_bar      : ndarray, shape (n_cells, n_qp)
    """
    n_cells, n_qp, _ = F_flat.shape
    F = F_flat.reshape(n_cells, n_qp, dim, dim)
    J = np.linalg.det(F)  # -> (n_cells, n_qp)

    check_jacobian_validity(
        J,
        domain=domain,
        cell_ids=cell_ids,
        step=step,
        t=t,
        stage="apply_f_bar:J",
        comm=comm,
    )

    J_bar_cell = np.mean(J, axis=1, keepdims=True)  # exact for uniform Gauss weights
    scale = (J_bar_cell / J) ** (1.0 / dim)
    F_bar = F * scale[..., None, None]
    J_bar = np.broadcast_to(J_bar_cell, (n_cells, n_qp)).copy()

    check_jacobian_validity(
        J_bar,
        domain=domain,
        cell_ids=cell_ids,
        step=step,
        t=t,
        stage="apply_f_bar:J_bar",
        comm=comm,
    )

    return F_bar.reshape(n_cells, n_qp, dim * dim), J_bar



def jaumann_step_rotation(dW: np.ndarray, Q_prev: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute incremental Jaumann rotation dR_J from spin increment dW (..., 3, 3)
    using the midpoint Cayley transform: dR = (I - 0.5*dW)^{-1} (I + 0.5*dW),
    and update accumulated spin frame Q_next = dR @ Q_prev if Q_prev is given.
    """
    eye = np.eye(3, dtype=np.float64)
    a = eye - 0.5 * dW
    b = eye + 0.5 * dW
    dR = np.linalg.solve(a, b)
    if Q_prev is None:
        return dR, dR
    Q_next = np.einsum("...ij,...jk->...ik", dR, Q_prev)
    return dR, Q_next


def corotate_strain_and_stress(
    stress_rate: StressRateMode,
    d_strain_spatial: np.ndarray,
    dt: float,
    *,
    R_curr: Optional[np.ndarray] = None,
    R_mid: Optional[np.ndarray] = None,
    Q_curr: Optional[np.ndarray] = None,
    Q_mid: Optional[np.ndarray] = None,
    dW_dt: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map spatial deformation rate / increment to corotated strain increment d_eps_hat
    and return the active frame rotation matrix R_frame used for stress push-forward.
    - 'green_naghdi': uses polar rotation R_mid / R_curr.
    - 'jaumann': uses spin-integrated rotation Q_mid / Q_curr (or updates from dW_dt * dt).
    """
    mode = stress_rate.lower()
    if mode == "green_naghdi":
        if R_mid is None or R_curr is None:
            raise ValueError("green_naghdi requires R_mid and R_curr.")
        # d_eps_hat = R_mid^T @ (D * dt) @ R_mid
        d_eps_hat = np.einsum("...ji,...jk,...kl->...il", R_mid, d_strain_spatial, R_mid)
        return d_eps_hat, R_curr

    if mode == "jaumann":
        if Q_curr is None:
            if dW_dt is None:
                raise ValueError("jaumann requires Q_curr or dW_dt.")
            eye = np.eye(3, dtype=np.float64)
            _, Q_curr = jaumann_step_rotation(dW_dt * dt, eye)
        frame_mid = Q_mid if Q_mid is not None else Q_curr
        d_eps_hat = np.einsum("...ji,...jk,...kl->...il", frame_mid, d_strain_spatial, frame_mid)
        return d_eps_hat, Q_curr

    raise ValueError(f"Unsupported stress_rate='{stress_rate}'. Expected 'green_naghdi' or 'jaumann'.")


def push_forward_stress(stress_corot: np.ndarray, R_frame: np.ndarray) -> np.ndarray:
    """Push corotated stress back to spatial Cauchy stress: sigma = R @ sigma_hat @ R^T."""
    return np.einsum("...ij,...jk,...lk->...il", R_frame, stress_corot, R_frame)