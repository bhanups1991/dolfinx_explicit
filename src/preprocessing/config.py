# ---
# block 1: geometry, material parameters, loading law, nondimensional groups
# ---
from dataclasses import dataclass

@dataclass      # Helps create simple objects that mostly hold data. Automatically generates boilerplate methods like __init__ and __repr__ for data containers.
class GeometryConfig:
    """Dimensional geometry for 2D plane-strain bar."""
    length: float          # L  [m]
    height: float          # H  [m]
    nx: int                # elements along x
    ny: int                # elements along y
    plane_strain: bool = True

@dataclass
class MaterialConfig:
    """Dimensional material properties for DF / DF+VP model."""
    rho: float             # density [kg/m^3]
    E: float               # Young's modulus [Pa]
    nu: float              # Poisson's ratio [-]
    sigma_pl: float        # characteristic plateau / yield stress [Pa]
    alpha_df: float        # DF yield surface shape parameter [-]
    hardening_params: dict # extra parameters for isotropic/kinematic hardening
    elas_mod: float        # following params required by vumat prop
    elas_pr: float
    plas_pr: float
    alfa: float
    beta: float
    rate_mu: float
    rate_eta: float
    var_a: float
    var_b: float
    var_d: float
    var_e: float
    var_p: float
    c1: float
    c2: float
    c3: float
    c4: float
    c0: float
    model_name: str = "small_strain_df"

@dataclass
class TimeConfig:
    """Global time-stepping parameters."""
    t_end: float           # total simulated time [s]
    dt_maximum: float      # maximum permitted time increment [s]
    save_every: int        # write output every N steps

    def __post_init__(self):
        if self.t_end <= 0.0:
            raise ValueError("t_end must be positive.")

        if self.dt_maximum <= 0.0:
            raise ValueError("dt_maximum must be positive.")

        if self.save_every < 1:
            raise ValueError("save_every must be >= 1.")

@dataclass
class LoadConfig:
    """Dimensional loading and pulse-shape parameters."""
    pulse_type: str        # "half_sine", "rectangular", etc.
    p_max: float           # P_max, peak applied pressure [Pa]
    rise_time: float       # t_r, rise time [s]
    pulse_duration: float  # T_p, total pulse duration [s]
    extra_params: dict     # shape-specific extras (e.g. skewness)

@dataclass
class OutputConfig:
    """Output and postprocessing settings."""
    output_dir: str
    save_fields: bool = True
    save_csv: bool = True
    plot_xt: bool = True

@dataclass
class NDConfig:
    """Non-dimensional scales and groups used throughout the study."""
    # base scales
    c_e: float             # elastic wav@dataclasse speed scale  c_e = sqrt(E/rho)
    x_scale: float         # length scale (L or c_e * T_p)
    t_scale: float         # time scale (L / c_e or T_p)
    sigma_scale: float     # stress scale (sigma_pl)

    # dimensionless input groups
    pi_p: float            # loading amplitude Pi_P  = P_max / sigma_pl
    pi_r: float            # loading rate   Pi_R    = t_r / (L / c_e)
    pi_g: float | None = None  # density gradient Pi_G, optional

    # placeholders for dimensionless outputs (to be filled after simulation)
    cp_tilde: float | None = None   # c_p / c_e, mean plastic-wave speed
    # more can be added later: attenuation factors, front sharpness, etc.

@dataclass
class SolverConfig:
    """differentiate between explicit or implicit"""
    solvertype: str
    finite_strain: bool = False

    def __post_init__(self):
        if self.solvertype not in {"implicit", "explicit"}:
            raise ValueError("choose correct solver type: implicit or explicit")

    @property
    def distal_stress_filename(self):
        if self.solvertype == "implicit":
            return "avg_distal_stress_implicit.csv"
        elif self.solvertype == "explicit":
            return "avg_distal_stress_explicit.csv"
    
    @property
    def midaxis_stress_filename(self):
        if self.solvertype == "implicit":
            return "midaxis_stress_implicit.csv"
        elif self.solvertype == "explicit":
            return "midaxis_stress_explicit.csv"
        
    @property
    def midaxis_strain_filename(self):
        if self.solvertype == "implicit":
            return "midaxis_strain_implicit.csv"
        elif self.solvertype == "explicit":
            return "midaxis_strain_explicit.csv"
