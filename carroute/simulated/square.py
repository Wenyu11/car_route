"""Low-speed training surrogate for the strict intersection, turn mirrored to the left."""
import math
import gymnasium as gym
import numpy as np
from carroute.perception.cone_fitting import features
from carroute.scenarios.registry import build_scenario
from carroute.scenarios.layouts import sample_layout

from carroute.planning.square_expert import teacher
from carroute.simulated.vehicle import vehicle_from_config


class SquareEnv(gym.Env):
    """Rear-axle bicycle, variable control distance and actuator lag, full body collision."""

    def __init__(self, config, seed=None):
        super().__init__()
        self.cfg = config["scenario"]
        self.initial_seed = seed
        self.vehicle = vehicle_from_config(config)
        self.dynamics = config["square"]["dynamics"]
        self.margin = config["reward"]["goal_margin"]
        if self.cfg.get("type", "square_turn") != "square_turn" or not self.cfg.get("strict_corner", True):
            raise ValueError("SquareEnv requires a strict corner")
        if self.vehicle.rear_axle_offset <= 0 or self.dynamics["lag_distance"] <= 0:
            raise ValueError("Expected calibrated rear axle and steering lag")
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), np.float32)

    def observe(self):
        return features(self.pose + self.np_random.normal(0, self.dynamics["pose_noise"]))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=self.initial_seed if seed is None else seed)
        self.initial_seed = None
        rng = self.np_random
        layout = (options or {}).get("layout") or sample_layout(rng, self.cfg.get("layout_ranges"))
        sc = dict(self.cfg, **layout)
        sc.update(turn_direction="left", strict_corner=True)
        track = build_scenario(sc)
        self.scenario = sc
        self.finish = track["reference_path"][-1, 1] - self.margin
        corner = track["reference_path"][-1, 0]
        self.cones = track["cones"] - [corner, 0]
        noise = self.dynamics["entry_noise"]
        self.pose = np.array([-corner, 0., 0.]) + rng.uniform(-noise, noise, 3)
        self.gain = rng.uniform(*self.dynamics["steering_gain"])
        self.steer = 0.
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        self.steps += 1
        x, y, yaw = self.pose
        u = float(action[0])
        ds = self.np_random.uniform(*self.dynamics["step_distance"])
        # Equivalent steer calibrated at 3 m/s on Town04, ~0.16 rad/m at u=0.46.
        self.steer += (u - self.steer) * (1 - math.exp(-ds / self.dynamics["lag_distance"]))
        delta = ds * math.tan(self.gain * self.steer) / self.vehicle.wheelbase
        angle = yaw + delta / 2
        x += ds * math.cos(angle) + self.vehicle.rear_axle_offset * (math.cos(yaw + delta) - math.cos(yaw))
        y += ds * math.sin(angle) + self.vehicle.rear_axle_offset * (math.sin(yaw + delta) - math.sin(yaw))
        yaw += delta
        self.pose[:] = x, y, yaw
        c, s = math.cos(yaw), math.sin(yaw)
        local = (self.cones - [x, y]) @ [[c, -s], [s, c]]
        gap = np.maximum(np.abs(local) - [self.vehicle.length / 2, self.vehicle.half_width], 0.)
        clearance = np.sqrt(np.min(np.sum(gap * gap, axis=1))) - self.dynamics["cone_radius"]
        failed = clearance <= 0 or abs(yaw) > 2.3 or abs(y) > 12 or x > 3
        passed = not failed and y >= self.finish and abs(x) < 1.5
        reward = ds + .05 * min(clearance, .4) - .2 * (u - self.steer) ** 2
        reward += 20. if passed else -20. if failed else 0.
        timeout = self.steps >= self.dynamics["max_steps"]
        reason = ("success" if passed else "collision" if clearance <= 0 else
                  "off_track" if failed else "timeout" if timeout else "running")
        info = {"success": bool(passed), "reason": reason, "clearance": float(clearance)}
        return self.observe(), float(reward), bool(passed or failed), timeout, info
