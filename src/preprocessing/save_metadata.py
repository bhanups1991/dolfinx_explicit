# --------------------------------------------------
# Save simulation metadata
# --------------------------------------------------

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np


def _to_jsonable(value):
    """Convert configuration and numerical values to JSON-compatible data."""

    if is_dataclass(value):
        return _to_jsonable(asdict(value))

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(key): _to_jsonable(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]

    if hasattr(value, "__dict__"):
        return _to_jsonable(vars(value))

    return value


def save_simulation_metadata(simulation, runtime=None,
                             filename="simulation_metadata.json"):
    """
    Save the principal simulation inputs and derived numerical parameters.
    """

    material = simulation.material

    metadata = {
        "schema_version": 1,

        "geometry": _to_jsonable(simulation.geometry),

        "material": _to_jsonable(material),

        "time": _to_jsonable(simulation.time_cfg),

        "loading": _to_jsonable(simulation.load_cfg),

        "output": _to_jsonable(simulation.output_cfg),

        "solver": {
            "type": simulation.solver_cfg.solvertype,
            "distal_stress_filename":
                simulation.solver_cfg.distal_stress_filename,
            "midaxis_stress_filename":
                simulation.solver_cfg.midaxis_stress_filename,
            "midaxis_strain_filename":
                simulation.solver_cfg.midaxis_strain_filename,
        },

        # XT normalization currently uses material.var_a.
        "postprocessing": {
            "xt_normalization_stress": float(material.var_a),
            "xt_normalization_source": "material.var_a",
            "midaxis_coordinates_filename": "midaxis_x_line.csv",
        },

        "runtime": _to_jsonable(runtime or {}),

        "files": {
            "metadata": filename,
            "midaxis_coordinates": "midaxis_x_line.csv",
            "xt_data": "xt_sigma_xx.npz",
            "xt_plot": "xt_sigma_xx.png",
        },
    }

    output_dir = Path(simulation.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / filename

    with metadata_path.open("w") as f:
        json.dump(metadata, f, indent=4)

    return metadata_path