"""Low-speed training surrogate for the strict intersection, turn mirrored to the left."""
import math
import gymnasium as gym
import numpy as np
from carroute.model.square import features
from carroute.simulated.scenario import build_scenario
from carroute.simulated.scenarios import sample_layout

REAR = 1.41
RADIUS = 5.3


def teacher(pose):
    """Feedback on rear axle error. Move outward before committing to the turn."""
    x, y, yaw = pose
    dx = x - REAR * math.cos(yaw) + RADIUS + 0.20
    dy = y - REAR * math.sin(yaw) - RADIUS + 0.87
    theta = min(math.pi / 2, max(0., math.atan2(dx, -dy)))
    error = dx * math.sin(theta) - dy * math.cos(theta) - RADIUS
    entry = min(1., max(0., (dx + .34) / .55 + .5))
    exit_ = min(1., max(0., (-dy - .34) / .55 + .5))
    steer = .51 * entry * exit_ + .36 * error + 1.45 * (theta - yaw)
    return min(1., max(-1., steer))


class SquareEnv(gym.Env):
    """Rear-axle bicycle, variable control distance and actuator lag, full body collision."""
    def __init__(self, config):
        self.cfg = config["scenario"]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), np.float32)

    def observe(self):
        return features(self.pose + self.np_random.normal(0, [.018, .018, .004]))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        layout = sample_layout(rng)
        sc = dict(self.cfg, **layout)
        sc.update(turn_direction="left", strict_corner=True)
        track = build_scenario(sc)
        self.finish = track["reference_path"][-1, 1] - 1.
        corner = track["reference_path"][-1, 0]
        self.cones = track["cones"] - [corner, 0]
        self.pose = np.array([-corner, 0., 0.]) + rng.uniform(-.06, .06, 3)
        self.gain = rng.uniform(.98, 1.05)
        self.steer = 0.
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        self.steps += 1
        x, y, yaw = self.pose
        u = float(action[0])
        ds = self.np_random.uniform(.09, .23)
        # Equivalent steer calibrated at 3 m/s on Town04, ~0.16 rad/m at u=0.46.
        self.steer += (u - self.steer) * (1 - math.exp(-ds / .27))
        delta = ds * math.tan(self.gain * self.steer) / 3.
        angle = yaw + delta / 2
        x += ds * math.cos(angle) + REAR * (math.cos(yaw + delta) - math.cos(yaw))
        y += ds * math.sin(angle) + REAR * (math.sin(yaw + delta) - math.sin(yaw))
        yaw += delta
        self.pose[:] = x, y, yaw
        c, s = math.cos(yaw), math.sin(yaw)
        local = (self.cones - [x, y]) @ [[c, -s], [s, c]]
        gap = np.maximum(np.abs(local) - [2.396, 1.082], 0.)
        clearance = np.sqrt(np.min(np.sum(gap * gap, axis=1))) - .44
        failed = clearance <= 0 or abs(yaw) > 2.3 or abs(y) > 12 or x > 3
        passed = not failed and y >= self.finish and abs(x) < 1.5
        reward = ds + .05 * min(clearance, .4) - .2 * (u - self.steer) ** 2
        reward += 20. if passed else -20. if failed else 0.
        return self.observe(), float(reward), bool(passed or failed), self.steps >= 230, {"success": bool(passed)}
