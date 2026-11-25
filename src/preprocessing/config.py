from dataclasses import dataclass, field


@dataclass
class GeometryConfig:
    """Dimensional geometry for 2D plane-strain bar."""
    length: float          # L  [m]
    height: float          # H  [m]
    nx: int                # elements along x
    ny: int                # elements along y
    plane_strain: bool = True


@dataclass
class MaterialConfig:
    """Dimensional material properties (universal elastic/inertial + optional DF/VP VUMAT params)."""
    rho: float             # density [kg/m^3]
    E: float               # Young's modulus [Pa]
    nu: float              # Poisson's ratio [-]

    # Optional Deshpande-Fleck / Peric VUMAT parameters
    plas_pr: float = 0.0
    alfa: float = 0.0
    beta: float = 0.0
    
    rate_mu: float = 0.0
    rate_eta: float = 0.0
    
    var_a: float = 0.0
    var_b: float = 0.0
    var_d: float = 0.0
    var_e: float = 0.0
    var_p: float = 0.0
    
    c1: float = 0.0
    c2: float = 0.0
    c3: float = 0.0
    c4: float = 0.0
    c0: float = 0.0
    model_name: str = "vumat"


@dataclass
class TimeConfig:
    """Global time-stepping parameters."""
    t_end: float           # total simulated time [s]
    dt_maximum: float      # maximum permitted time increment [s]
    save_every: int = 1    # write output every N steps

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
    extra_params: dict = field(default_factory=dict)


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
    c_e: float             # elastic wave speed scale c_e = sqrt(E/rho)
    x_scale: float         # length scale (L or c_e * T_p)
    t_scale: float         # time scale (L / c_e or T_p)
    sigma_scale: float     # stress scale (sigma_pl)
    pi_p: float            # loading amplitude Pi_P = P_max / sigma_pl
    pi_r: float            # loading rate Pi_R = t_r / (L / c_e)
    pi_g: float | None = None
    cp_tilde: float | None = None


@dataclass
class SolverConfig:
    """Explicit solver configuration."""
    solvertype: str = "explicit"
    finite_strain: bool = False

    def __post_init__(self):
        if self.solvertype not in {"implicit", "explicit"}:
            raise ValueError("choose correct solver type: implicit or explicit")

    @property
    def distal_stress_filename(self):
        return f"avg_distal_stress_{self.solvertype}.csv"

    @property
    def midaxis_stress_filename(self):
        return f"midaxis_stress_{self.solvertype}.csv"

    @property
    def midaxis_strain_filename(self):
        return f"midaxis_strain_{self.solvertype}.csv"