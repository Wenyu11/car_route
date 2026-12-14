"""Low-speed, no-slip four-wheel steering in rear-axle coordinates, X forward, Y left."""
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

from carroute.simulated.vehicle import Body


WHEELS = ("FL", "FR", "RL", "RR")


class Twist(NamedTuple):
    # Normalized by longitudinal speed, not the length of the rear axle path.
    yaw: float = 0.       # yaw rate / longitudinal speed [1/m]
    lateral: float = 0.   # lateral speed / longitudinal speed


@dataclass(frozen=True)
class Limit:
    min_deg: float
    max_deg: float
    rate_deg_s: float

    def __post_init__(self):
        if not (-90 < self.min_deg < 0 < self.max_deg < 90 and
                0 < self.rate_deg_s < math.inf):
            raise ValueError("Invalid individual steering limits")


@dataclass(frozen=True)
class FixedWheel:
    """A non-steerable wheel is aligned with the longitudinal axis."""
    min_deg = max_deg = rate_deg_s = 0.


@dataclass(frozen=True)
class FourWheelSteering:
    body: Body
    limits: tuple[Limit | FixedWheel, ...]

    @classmethod
    def from_config(cls, cfg):
        geometry = dict(cfg)
        limits = geometry.pop("steering")
        front = geometry.pop("front_only", False)
        if type(front) is not bool or set(limits) != set(WHEELS[:2] if front else WHEELS):
            raise ValueError("Steerable wheels do not match the selected steering mode")
        return cls(Body(**geometry), tuple(Limit(**limits[key]) if key in limits else FixedWheel()
                                          for key in WHEELS))

    def __post_init__(self):
        if len(self.limits) != 4:
            raise ValueError("Expected four wheel limits")

    @property
    def centres(self):
        b = self.body
        return ((b.wheelbase, b.front_track/2), (b.wheelbase, -b.front_track/2),
                (0., b.rear_track/2), (0., -b.rear_track/2))

    def angles(self, state):
        k, v = state
        return tuple(math.degrees(math.atan2(v + x*k, 1 - y*k)) for x, y in self.centres)

    def check(self, state):
        for angle, limit in zip(self.angles(state), self.limits):
            if not limit.min_deg - 1e-8 <= angle <= limit.max_deg + 1e-8:
                raise ValueError("Twist exceeds a wheel limit")
        return state

    def from_angles(self, angles):
        """Accept four individual wheel commands only if all wheels can roll without slip."""
        angles = np.asarray(angles, dtype=float)
        if angles.shape != (4,) or not np.isfinite(angles).all():
            raise ValueError("Expected four finite steering angles in degrees")
        x, y = np.array(self.centres).T
        tangent = np.tan(np.radians(angles))
        a = np.column_stack((x + tangent*y, np.ones(4)))
        state = Twist(*map(float, np.linalg.lstsq(a, tangent, rcond=None)[0]))
        if not np.allclose(self.angles(state), angles, atol=1e-6, rtol=0):
            raise ValueError("Inconsistent wheel angles for no-slip motion")
        return self.check(state)

    def lock(self, sign):
        """Extreme feasible yaw per metre. Each wheel contributes two half planes."""
        if sign not in (-1, 1):
            raise ValueError("Expected signed turn direction")
        if isinstance(self.limits[2], FixedWheel):
            # The rear axle cannot move sideways. Either front wheel may bind.
            radii = []
            for (x, y), limit in zip(self.centres[:2], self.limits[:2]):
                angle = limit.max_deg if sign > 0 else -limit.min_deg
                radii.append(x/math.tan(math.radians(angle)) + sign*y)
            return self.check(Twist(sign/max(radii), 0.))
        bounds = []
        for (x, y), limit in zip(self.centres, self.limits):
            for angle in (limit.min_deg, limit.max_deg):
                t = math.tan(math.radians(angle))
                bounds.append((x + t*y, t))
        best = Twist()
        for i, (m, b) in enumerate(bounds):
            for n, c in bounds[:i]:
                if abs(m-n) < 1e-12:
                    continue
                k = (b-c)/(m-n)
                candidate = Twist(k, b-m*k)
                if sign*k > sign*best.yaw and all(
                        lim.min_deg-1e-8 <= a <= lim.max_deg+1e-8
                        for a, lim in zip(self.angles(candidate), self.limits)):
                    best = candidate
        if best.yaw == 0:
            raise ValueError("No feasible steering lock")
        return best

    def _slew(self, current, target, dt):
        # Intersect the segment in (yaw, lateral) with each wheel's reachable
        # angular interval. Clipping the four angles separately would induce slip.
        if current == target:
            return current
        k, v = current
        dk, dv = target.yaw-k, target.lateral-v
        fraction = 1.
        for (x, y), limit in zip(self.centres, self.limits):
            if isinstance(limit, FixedWheel):
                continue
            angle = math.degrees(math.atan2(v+x*k, 1-y*k))
            goal = math.degrees(math.atan2(target.lateral+x*target.yaw, 1-y*target.yaw))
            travel = limit.rate_deg_s*dt
            if abs(goal-angle) > travel:
                t = math.tan(math.radians(angle + math.copysign(travel, goal-angle)))
                fraction = min(fraction, (t*(1-y*k)-v-x*k)/(dv+(x+t*y)*dk))
        if fraction >= 1.:
            return target
        return Twist(k+fraction*dk, v+fraction*dv)

    def step(self, pose, state, target, speed, dt, cones=None, radius=0.):
        """Advance one command. Integrate the body twist at each substep midpoint."""
        self.check(state)
        self.check(target)
        if not (0 < dt < math.inf and 0 <= speed < math.inf and 0 <= radius < math.inf
                and np.isfinite(pose).all()):
            raise ValueError("Invalid simulation step")
        x, y, heading = map(float, pose)
        extent = math.hypot(self.body.length-self.body.rear_overhang, self.body.width/2)
        bound = max(math.hypot(1., s.lateral)+extent*abs(s.yaw) for s in (state, target))
        count = max(1, math.ceil(dt/.01), math.ceil(speed*dt*bound/.02))
        ds = speed*dt/count
        samples = [(x, y, heading)]
        for _ in range(count):
            end = self._slew(state, target, dt/count)
            half = ds*(state.yaw+end.yaw)/4
            lateral = (state.lateral+end.lateral)/2
            c, s = math.cos(heading+half), math.sin(heading+half)
            chord = ds*math.sin(half)/half if half else ds
            x += chord*(c-lateral*s)
            y += chord*(s+lateral*c)
            heading += 2*half
            state = end
            samples.append((x, y, heading))
        gap = math.inf
        if cones is not None:
            gap = float(clearances(self.body, np.asarray(samples), cones, radius).min())
        return np.array(samples[-1]), state, gap


def clearances(body, poses, cones, radius):
    """Signed distance from oriented rectangular body to the closest cone at each pose."""
    x, y, yaw = np.moveaxis(poses, -1, 0)
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    dx, dy = cones[:, 0]-x[..., None], cones[:, 1]-y[..., None]
    longitudinal = np.maximum(np.abs(dx*c+dy*s-body.offset)-body.length/2, 0.)
    lateral = np.maximum(np.abs(dy*c-dx*s)-body.width/2, 0.)
    return np.sqrt((longitudinal**2+lateral**2).min(axis=-1))-radius
