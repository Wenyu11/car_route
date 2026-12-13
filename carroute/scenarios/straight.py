"""Minimal standalone course used to test new vehicles and observation pipelines."""
import numpy as np

from carroute.scenarios.geometry import resample_uniform


def build_straight(config):
    length = float(config["entry_len"])
    width = float(config["corridor_half_width"])
    spacing = float(config["cone_spacing"])
    ds = float(config.get("ds", .05))
    if min(length, width, spacing, ds) <= 0:
        raise ValueError("Straight course dimensions must be positive")
    endpoints = np.array([[0., 0.], [length, 0.]])
    path = resample_uniform(endpoints, ds)
    edge = resample_uniform(endpoints, spacing)
    left, right = edge + [0., width], edge - [0., width]
    return {
        "direction": "straight",
        "reference_path": path,
        "tangent_yaw": np.zeros(len(path)),
        "left_edge": left,
        "right_edge": right,
        "cones": np.vstack((left, right)),
        "entry_pose": np.zeros(3),
        "goal_arclength": length,
    }
