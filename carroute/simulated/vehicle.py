"""Low-speed Ackermann geometry. Pose reference is always the rear axle centre."""
from dataclasses import dataclass
import math

import numpy as np

from carroute.common.geometry import to_ego_frame


@dataclass(frozen=True)
class Body:
    length: float
    width: float
    height: float
    wheelbase: float
    front_track: float
    rear_track: float
    rear_overhang: float

    def __post_init__(self):
        dimensions = (self.length, self.width, self.height, self.wheelbase,
                      self.front_track, self.rear_track, self.rear_overhang)
        if not all(math.isfinite(x) and x > 0 for x in dimensions):
            raise ValueError("Vehicle dimensions and angles must be finite and positive")
        if (self.wheelbase + self.rear_overhang >= self.length or
                max(self.front_track, self.rear_track) > self.width):
            raise ValueError("Inconsistent overhang or track")

    @property
    def offset(self):
        return self.length/2 - self.rear_overhang

    def wheels(self):
        return np.array([[x, side*track/2] for x, track in
                         ((self.wheelbase, self.front_track), (0., self.rear_track))
                         for side in (1, -1)])

    def gaps(self, cones, pose, radius):
        pts = to_ego_frame(cones, pose[:2], pose[2])
        outside = np.maximum(abs(pts - [self.offset, 0.]) - [self.length/2, self.width/2], 0.)
        wheel = pts[:, None, :] - self.wheels()
        return (float(np.linalg.norm(outside, axis=1).min() - radius),
                float(np.linalg.norm(wheel, axis=2).min() - radius))


@dataclass(frozen=True)
class Vehicle(Body):
    inner_steer_deg: float

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.inner_steer_deg < 90:
            raise ValueError("Invalid steering angle")

    @property
    def max_curvature(self):
        return 1 / (self.wheelbase / math.tan(math.radians(self.inner_steer_deg)) + self.front_track/2)

    def step(self, pose, curvature, distance, cones, radius):
        k = float(np.clip(curvature, -self.max_curvature, self.max_curvature))
        x, y, heading = pose
        gap = wheel_gap = math.inf
        # Limit travel per sample, including rotational motion of the far front corner.
        sweep = distance*(1 + abs(k)*math.hypot(self.length-self.rear_overhang, self.width/2))
        count = max(1, math.ceil(sweep / .02))
        for index in range(1, count+1):
            ds = distance*index/count
            half = ds*k/2
            chord = ds*math.sin(half)/half if half else ds
            next_pose = np.array([x+chord*math.cos(heading+half), y+chord*math.sin(heading+half),
                                  heading+2*half])
            body, wheels = self.gaps(cones, next_pose, radius)
            gap, wheel_gap = min(gap, body), min(wheel_gap, wheels)
            if gap <= 0:
                break
        return next_pose, gap, wheel_gap
