"""
Generate a 2-panel publication-ready verification figure (Section 3.1):
  (a) Finite-strain frame indifference (objectivity) under 180 deg rigid rotation.
  (b) Discrete energy conservation in 3D finite-strain dynamic oscillation.

Benchmarks executed:
  1. run_objectivity_test()          -- Pre-stretches a 3D Hex8 unit cube by 1% along x
     (F_0 = diag(1.01, 1, 1)), rotates it rigidly by 0 -> 180 deg about the z-axis in
     180 increments, and compares solver Cauchy stress components (sigma_xx, sigma_yy,
     sigma_xy) against the analytical push-forward Q(theta) * sigma_0 * Q(theta)^T.
  2. run_energy_conservation_test()  -- Invokes the exact 3D Hex8 fixed-fixed copper bar
     regression benchmark from tests/test_energy_conservation.py via ExplicitDynamicsSolver
     (dt = 1e-7 s, 250 steps, v0 = 5 m/s) and tracks KE(t), IE(t), and relative drift
     |KE(t) + IE(t) - KE(0)| / KE(0).

Outputs:
  - paper/figures/verification/fig_verification_suite.pdf (and companion raster/vector formats)
  - Console summary of peak objectivity stress error (GPa) and peak relative energy error.
"""

from pathlib import Path
import sys
import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh
import matplotlib.pyplot as plt

# Ensure repository root and src/ are importable when executed directly from benchmarks/
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from src.preprocessing.config import MaterialConfig
from src.materials.vumat_material import VUMATMaterialModel
from src.preprocessing.fem_fields import FieldBuilder
from src.solvers.explicit_forces import ExplicitForceAssembler
from src.postprocessing.plot_style import PALETTE, apply_paper_style, save_figure
from tests.test_energy_conservation import run_3d_elastic_bar_explicit


def run_objectivity_test():
    """
    Verify material frame indifference (objectivity) under a 180 deg 3D rigid rotation.

    Method:
      1. Pre-stretches a single 3D Hex8 unit cube by lambda_x = 1.01 along x over 10
         increments in the elastic regime (A = 1.0 TPa) to establish initial spatial
         Cauchy stress sigma_0.
      2. Superposes an incremental rigid-body rotation Q(theta) about the z-axis from
         0 deg to 180 deg in 1 deg steps (F(theta) = Q(theta) * F_0).
      3. Compares numerical spatial Cauchy stress components (sigma_xx, sigma_yy, sigma_xy)
         recovered via Green-Naghdi polar decomposition against the exact objective
         transformation sigma_exact(theta) = Q(theta) * sigma_0 * Q(theta)^T.

    Verification metric:
      Maximum component-wise stress discrepancy max |sigma_ij^num - sigma_ij^exact|
      remains at machine precision (~1e-13 GPa) across the full 180 deg rotation.
    """
    # --- 1. Build 3D Hex8 unit cube and high-yield elastic VUMAT model ---
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facet_tags = mesh.meshtags(domain, fdim, np.array([], dtype=np.int32), np.array([], dtype=np.int32))

    # Elastic regime (large A prevents yielding)
    material = MaterialConfig(rho=7850.0, E=200.0e9, nu=0.3)
    model = VUMATMaterialModel.from_johnson_cook(material, E=200.0e9, nu=0.3, A=1.0e12, ndim=3)

    fields = FieldBuilder(domain, finite_strain=True)
    fields.build()
    u = fem.Function(fields.V, name="u")

    assembler = ExplicitForceAssembler(domain, facet_tags, fields, model, material)
    assembler.build_cached_forms(u)

    state = {
        "stress": np.zeros((1, assembler.n_qp, 6), dtype=np.float64),
        "statev": np.zeros((1, assembler.n_qp, model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "enerinelas": np.zeros((1, assembler.n_qp), dtype=np.float64),
        "density": np.full((1, assembler.n_qp), material.rho, dtype=np.float64),
    }

    coords = fields.V.tabulate_dof_coordinates()
    dt = 1.0e-6

    # --- 2. Pre-stretch 1% along x over 10 increments to establish sigma_0 ---
    lam_x = 1.01
    for s in range(1, 11):
        frac = s / 10.0
        u_vals = np.zeros_like(coords)
        u_vals[:, 0] = (lam_x - 1.0) * frac * coords[:, 0]
        u.x.array[:] = u_vals.reshape(-1)
        u.x.scatter_forward()
        assembler.update_stress_with_vumat(dt=dt, constitutive_state=state, steptime=s * dt, totaltime=s * dt)

    # Initial spatial Cauchy stress tensor sigma_0 (3x3)
    sigma0 = assembler.sigma_dg.x.array.reshape(-1, 3, 3)[0].copy()

    # --- 3. Superpose 180 deg rigid-body rotation about z and compare against Q * sigma_0 * Q^T ---
    n_rot = 180
    angles_deg = np.linspace(0.0, 180.0, n_rot + 1)
    num_s = np.zeros((n_rot + 1, 3))  # xx, yy, xy
    ana_s = np.zeros((n_rot + 1, 3))
    num_s[0] = [sigma0[0, 0], sigma0[1, 1], sigma0[0, 1]]
    ana_s[0] = num_s[0]

    X_stretched = coords.copy()
    X_stretched[:, 0] *= lam_x

    for i in range(1, n_rot + 1):
        th = np.deg2rad(angles_deg[i])
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

        x_rot = X_stretched @ R.T
        u.x.array[:] = (x_rot - coords).reshape(-1)
        u.x.scatter_forward()
        assembler.update_stress_with_vumat(
            dt=dt, constitutive_state=state, steptime=(10 + i) * dt, totaltime=(10 + i) * dt
        )

        sig_num = assembler.sigma_dg.x.array.reshape(-1, 3, 3)[0]
        num_s[i] = [sig_num[0, 0], sig_num[1, 1], sig_num[0, 1]]

        sig_exact = R @ sigma0 @ R.T
        ana_s[i] = [sig_exact[0, 0], sig_exact[1, 1], sig_exact[0, 1]]

    return angles_deg, num_s * 1e-9, ana_s * 1e-9  # GPa

def run_energy_conservation_test():
    """
    Run the exact 3D Hex8 elastic-bar energy-conservation benchmark from
    tests/test_energy_conservation.py via ExplicitDynamicsSolver.

    Geometry & setup:
      0.04 m x 0.01 m x 0.01 m copper bar (8 x 2 x 2 Hex8, rho = 8960 kg/m^3,
      E = 124 GPa, nu = 0.34), fixed-fixed ends, v_x(X, 0) = 5 sin(pi X / L) m/s,
      dt = 1e-7 s (250 steps, t_end = 25 us, CFL ~ 0.092).
    """
    ke0, _, _, _, _, _, history = run_3d_elastic_bar_explicit(
        MPI.COMM_WORLD, n_steps=250, dt=1.0e-7, return_history=True
    )
    t_hist = [0.0] + [h["t"] * 1e6 for h in history]
    ke_hist = [ke0 * 1e3] + [h["KE"] * 1e3 for h in history]   # mJ
    ie_hist = [0.0] + [h["IE"] * 1e3 for h in history]         # mJ
    err_hist = [0.0] + [h["err"] for h in history]
    return np.array(t_hist), np.array(ke_hist), np.array(ie_hist), np.array(err_hist)

def make_figure(out_dir: Path) -> None:
    """
    Assemble, style, and export the 2-panel Section 3.1 verification figure.

    Layout:
      - Panel (a): Analytical Cauchy stress trajectories (solid curves) overlaid with
        sampled solver values (hollow markers every 15 deg) and a top horizontal legend.
      - Panel (b): Time histories of kinetic energy (KE), internal energy (IE), and
        conserved total mechanical energy (KE + IE) with a top horizontal legend.
    """
    # --- 1. Run objectivity and discrete energy conservation benchmarks ---
    apply_paper_style()
    ang, num_s, ana_s = run_objectivity_test()
    t_us, ke, ie, rel_err = run_energy_conservation_test()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True)

    # --- 2. Panel (a): Frame indifference (analytical lines vs. solver markers) ---
    step_mk = 15
    specs = [
        (0, PALETTE["blue"], "o", r"$\sigma_{xx}$"),
        (1, PALETTE["vermilion"], "s", r"$\sigma_{yy}$"),
        (2, PALETTE["green"], "^", r"$\sigma_{xy}$"),
    ]
    for idx, color, mk, lbl in specs:
        ax1.plot(ang, ana_s[:, idx], color=color, lw=1.4)
        ax1.plot(
            ang[::step_mk],
            num_s[::step_mk, idx],
            linestyle="none",
            marker=mk,
            color=color,
            ms=4.0,
            mfc="none",
            mew=1.1,
        )
        # Combined legend handle (line + hollow marker)
        ax1.plot([], [], color=color, lw=1.4, marker=mk, ms=4.0, mfc="none", mew=1.1, label=lbl)

    ax1.set_xlabel(r"Rotation angle $\theta$ (deg)")
    ax1.set_ylabel(r"Cauchy stress $\sigma_{ij}$ (GPa)")
    ax1.set_title(r"(a) Frame indifference (objectivity)", pad=22)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        handlelength=2.0,
        columnspacing=1.2,
    )

    # --- 3. Panel (b): Discrete energy conservation (no overlapping inset) ---
    ax2.plot(t_us, ke, color=PALETTE["blue"], label=r"$KE$")
    ax2.plot(t_us, ie, color=PALETTE["vermilion"], ls="--", label=r"$IE$")
    ax2.plot(t_us, ke + ie, color=PALETTE["black"], ls=":", lw=1.5, label=r"$KE+IE$")
    ax2.set_xlabel(r"Time $t$ ($\mu$s)")
    ax2.set_ylabel(r"Energy (mJ)")
    ax2.set_title(r"(b) Discrete energy conservation", pad=22)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        handlelength=1.8,
        columnspacing=1.2,
    )

    # --- 4. Save publication figure and report quantitative verification errors ---
    save_figure(fig, out_dir / "fig_verification_suite")
    print(f"Saved {out_dir / 'fig_verification_suite.pdf'}")
    print(f"Max objectivity error: {np.max(np.abs(num_s - ana_s)):.3e} GPa")
    print(f"Max relative energy error: {np.max(rel_err):.3e}")


if __name__ == "__main__":
    make_figure(Path("paper/figures/verification"))