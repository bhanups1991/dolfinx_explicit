"""
Vectorized 2D plane-strain finite-strain kinematics for Total Lagrangian
explicit dynamics with Abaqus VUMAT (Green-Naghdi co-rotational frame).

References:
- Belytschko, T. et al. (2014). Nonlinear Finite Elements for Continua and Structures (2nd ed.). Wiley.
- Holzapfel, G. A. (2000). Nonlinear Solid Mechanics. Wiley.
- Hughes, T. J. R., & Winget, J. (1980). IJNME, 15(12), 1862-1867.
"""

from __future__ import annotations
import numpy as np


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

    # J * F^{-T} for 2x2: [[F22, -F21], [-F12, F11]]
    F11, F12, F21, F22 = F_new[..., 0], F_new[..., 1], F_new[..., 2], F_new[..., 3]

    P = np.empty_like(F_new)
    P[..., 0] = sig11 * F22 - sig12 * F12
    P[..., 1] = -sig11 * F21 + sig12 * F11
    P[..., 2] = sig12 * F22 - sig22 * F12
    P[..., 3] = -sig12 * F21 + sig22 * F11
    return P, sigma_spatial