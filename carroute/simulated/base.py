"""Shared Gym lifecycle, observations and scoring for route backends."""
from abc import ABC, abstractmethod

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from carroute.simulated.reward import check_termination, compute_reward
from carroute.scenarios.registry import build_scenario
from carroute.scenarios.layouts import episode_layout
from carroute.perception.bev import build_observation
from carroute.control.pi_speed import PISpeedController
from carroute.control.pure_pursuit import PurePursuitController
from carroute.simulated.vehicle import vehicle_from_config
from carroute.common.geometry import heading_error, project_to_path, to_ego_frame
from carroute.planning.hybrid_astar import HybridAStarPlanner


class RouteEnv(gym.Env, ABC):
    metadata = {"render_modes": []}

    def __init__(self, config=None, seed=None, *, fixed_speed=False):
        super().__init__()
        self.cfg = config or {}
        self._sc = self.cfg.get("scenario", {})
        direction = self._sc.get("turn_direction", "left")

        env = self.cfg.get("env", {})
        self.vehicle = vehicle_from_config(self.cfg)
        self.dt = env.get("dt", 0.1)
        self.v_max = env.get("v_max", 5.0)
        self.v_target = env.get("v_target", 3.0)
        self.idle_speed = env.get("idle_speed") if fixed_speed else None
        self.steer_only = self.idle_speed is not None
        self.max_accel = env.get("max_accel", self.vehicle.max_accel)
        self.max_steer_angle = env.get("max_steer_angle", self.vehicle.max_steer_angle)
        self.wheelbase = env.get("wheelbase", self.vehicle.wheelbase)
        self.max_steps = env.get("max_steps", 300)
        self.collision_dist = env.get("car_half_width", self.vehicle.half_width) + env.get("cone_radius", 0.3)

        sens = self.cfg.get("sensor", {})
        self.bev_h = sens.get("bev_h", 96)
        self.bev_w = sens.get("bev_w", 96)

        exp = self.cfg.get("expert", {})
        self.pp = PurePursuitController(exp.get("lookahead", 2.5), self.wheelbase, self.max_steer_angle)
        self._pi_kw = dict(
            target_speed=exp.get("target_speed", self.v_target),
            kp=exp.get("kp", 1.0), ki=exp.get("ki", 0.1), dt=self.dt, max_u=1.0,
        )
        self.planner_name = exp.get("planner", "pure_pursuit")
        self.hastar = None
        self._clearance = exp.get("clearance", self.collision_dist + 0.6)

        self.state_dim = 2 if self.steer_only else 3
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1 if self.steer_only else 2,), dtype=np.float32
        )
        self.observation_space = spaces.Dict({
            "bev": spaces.Box(0.0, 1.0, shape=(1, self.bev_h, self.bev_w), dtype=np.float32),
            "state": spaces.Box(-1.0, 1.0, shape=(self.state_dim,), dtype=np.float32),
        })

        self.rng = np.random.default_rng(seed)
        self._setup(direction if direction != "random" else "left")
        self.render_mode = None

    def _setup(self, direction, scenario=None):
        sc = dict(self._sc if scenario is None else scenario)
        sc["turn_direction"] = direction
        self.scenario = build_scenario(sc)
        self._current_direction = self.scenario.get("direction", direction)
        self.path = self.scenario["reference_path"]
        self.path_yaw = self.scenario["tangent_yaw"]
        self.cones = self.scenario["cones"]
        self.goal = self.scenario["goal_arclength"]
        self.expert_path = self.path
        if self.planner_name == "hybrid_astar":
            self.hastar = HybridAStarPlanner(
                wheelbase=self.wheelbase,
                max_steer_angle=self.max_steer_angle,
                clearance=self._clearance,
                turn_radius=sc.get("turn_radius", 5.0),
            )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        scenario, noise = episode_layout(self.cfg, self.rng, options)
        self._setup(scenario["turn_direction"], scenario)
        pose = tuple(self.rng.uniform(-noise, noise) for _ in range(3))
        self._spawn(*pose)
        self._steer, self._throttle = 0.0, 0.0
        self._prev_steer = 0.0
        self._prev_s = 0.0
        self._step = 0
        self.pi = PISpeedController(**self._pi_kw)
        if self.hastar is not None:
            goal = (self.path[-1][0], self.path[-1][1], self.path_yaw[-1])
            plan = self.hastar.plan(pose, goal, self.cones)
            if plan is not None:
                self.expert_path = np.ascontiguousarray(plan[:, :2])
        self._after_reset()
        return self._obs(), {}

    def _after_reset(self):
        """Optional physics tick before producing the first observation."""

    @abstractmethod
    def _spawn(self, x, y, yaw):
        """Place the vehicle in scene coordinates."""

    @abstractmethod
    def _advance(self, steer, throttle):
        """Apply control and advance the underlying simulator."""

    @abstractmethod
    def ego_pose(self):
        """Return scene x, y and heading (metres, radians)."""

    @abstractmethod
    def speed(self):
        """Return speed in m/s."""

    @property
    def direction(self):
        return self._current_direction

    @property
    def steps(self):
        return self._step

    def cone_rows(self, rng, noise):
        x, y, yaw = self.ego_pose()
        cones = to_ego_frame(self.cones, [x, y], yaw)
        cones += rng.normal(0., noise, cones.shape)
        split = len(self.scenario["left_edge"])
        return cones[:split], cones[split:]

    def _obs(self):
        x, y, yaw = self.ego_pose()
        cones = to_ego_frame(self.cones, [x, y], yaw)
        state = [self.speed() / self.v_max, self._steer]
        if not self.steer_only:
            state.append(self._throttle)
        return build_observation(cones, np.array(state, dtype=np.float32),
                                 self.rng, self.cfg.get("sensor", {}))

    def with_speed_control(self, steer):
        if self.steer_only:
            return np.array([steer], dtype=np.float32)
        return np.array([steer, self.pi.control(self.speed())], dtype=np.float32)

    def expert_action(self):
        x, y, yaw = self.ego_pose()
        return self.with_speed_control(self.pp.steer(self.expert_path, np.array([x, y]), yaw))

    def _collision(self, x, y):
        distances = np.linalg.norm(self.cones - [x, y], axis=1)
        return bool(np.any(distances < self.collision_dist))

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.steer_only:
            steer, throttle = float(action[0]), 0.0
        else:
            steer, throttle = float(action[0]), float(action[1])
        self._steer, self._throttle = steer, throttle

        self._advance(steer, throttle)
        x, y, yaw = self.ego_pose()
        speed = self.speed()
        s, lateral, tangent_yaw = project_to_path(self.path, np.array([x, y]))
        h_err = heading_error(tangent_yaw, yaw)
        collided = self._collision(x, y)

        rw = self.cfg.get("reward", {})
        v_target = self.idle_speed if self.steer_only else self.v_target
        r, comps = compute_reward(
            self._prev_s, s, lateral, h_err, speed, v_target, collided,
            self._prev_steer, steer, rw,
        )
        self._prev_s = s
        self._prev_steer = steer
        self._step += 1

        done, success, reason = check_termination(
            s, lateral, collided, self._step, rw, self.goal, self.max_steps
        )
        if success:
            r += rw.get("success_bonus", 50.0)

        info = {
            "success": success,
            "reason": reason,
            "s": s,
            "lateral": lateral,
            "speed": speed,
            "reward_components": comps,
            "collided": collided,
        }
        return self._obs(), float(r), bool(done), False, info
