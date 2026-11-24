# ---
# block 3: boundary conditions and time-dependent loading
# ---
import numpy as np
from preprocessing.config import LoadConfig

class LoadPulse:
    """Calculates the time-dependent pressure value based on the selected pulse type."""
    def __init__(self, config: LoadConfig):
        """Stores the pulse configuration (max pressure, duration, etc.)"""
        self.config = config

    def value(self, t: float) -> float:
        """Return the time-dependent applied pressure."""

        pulse_type = self.config.pulse_type
        p_max = self.config.p_max
        tr = self.config.rise_time
        tp = self.config.pulse_duration

        if tr < 0.0 or tp <= 0.0:
            raise ValueError("Invalid pulse rise time or duration.")

        if tr > tp:
            raise ValueError("rise_time cannot exceed pulse_duration.")

        if pulse_type == "rectangular":

            if t < 0.0 or t > tp:
                return 0.0

            if tr == 0.0:
                return p_max

            if t < tr:
                return p_max * t / tr

            return p_max

        elif pulse_type == "half_sine":

            if 0.0 <= t <= tp:
                return p_max * np.sin(np.pi * t / tp)

            return 0.0

        else:
            raise NotImplementedError(
                f"Pulse '{pulse_type}' is not implemented."
            )