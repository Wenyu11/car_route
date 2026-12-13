"""Rear axle feedback used for generating demonstrations, never at inference."""
import math
from functools import lru_cache
from pathlib import Path

from carroute.common.config import load_config
from carroute.simulated.vehicle import vehicle_from_config


class SquareExpert:
    def __init__(self, config):
        self.rear = vehicle_from_config(config).rear_axle_offset
        self.params = config["expert"]
        if self.params["transition"] <= 0 or self.params["tracking_radius"] <= 0:
            raise ValueError("Invalid square expert geometry")

    def __call__(self, pose):
        x, y, yaw = pose
        p = self.params
        radius = p["tracking_radius"]
        dx = x - self.rear * math.cos(yaw) + radius + p["exit_offset"]
        dy = y - self.rear * math.sin(yaw) - radius + p["outward_offset"]
        theta = min(math.pi / 2, max(0., math.atan2(dx, -dy)))
        error = dx * math.sin(theta) - dy * math.cos(theta) - radius

        def ramp(distance):
            return min(1., max(0., distance / p["transition"] + .5))

        steer = (p["feedforward"] * ramp(dx + p["preview"]) * ramp(-dy - p["preview"]) + p["lateral_gain"] * error
                 + p["heading_gain"] * (theta - yaw))
        return min(1., max(-1., steer))


@lru_cache(maxsize=1)
def _default_expert():
    return SquareExpert(load_config(Path(__file__).resolve().parents[2] / "configs/square.yaml"))


def teacher(pose):
    """Compatibility function using the released square profile."""
    return _default_expert()(pose)
