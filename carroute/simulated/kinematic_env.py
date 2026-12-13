"""纯 numpy 运动学自行车模型环境（离线可跑，用于 BC/RL/评估与冒烟测试）。

与后续 CARLA 后端实现同一 gymnasium 接口，CARLA 装好后切换后端即可。
动力学：自行车模型 x'=v·cos(yaw), y'=v·sin(yaw), yaw'=(v/L)·tan(δ)。
观测：{'bev': (1,H,W) 锥桶占据图, 'state': [v/vmax, steer, (throttle)]}。
动作：油门模式连续 [steer, throttle] ∈ [-1,1]；怠速转向-only 模式 [steer] ∈ [-1,1]。
怠速模式：env.idle_speed 设为 float 即启用——车速恒等于 idle_speed，动作仅 1 维转向角。
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from carroute.simulated.reward import check_termination, compute_reward
from carroute.simulated.scenario import build_scenario
from carroute.simulated.scenarios import episode_layout
from carroute.simulated.sensor import build_observation
from carroute.simulated.controller import PISpeedController, PurePursuitController
from carroute.simulated.vehicle import vehicle_from_config
from carroute.common.geometry import heading_error, project_to_path, to_ego_frame
from carroute.planning.hybrid_astar import HybridAStarPlanner


class KinematicEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config=None, seed=None):
        super().__init__()
        self.cfg = config or {}
        self._sc = self.cfg.get("scenario", {})
        self._random_direction = self._sc.get("turn_direction", "left") == "random"
        self._base_direction = self._sc.get("turn_direction", "left")

        env = self.cfg.get("env", {})
        self.vehicle = vehicle_from_config(self.cfg)
        self.dt = env.get("dt", 0.1)
        self.v_max = env.get("v_max", 5.0)
        self.v_target = env.get("v_target", 3.0)
        self.idle_speed = env.get("idle_speed", None)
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
        self._setup(self._base_direction if not self._random_direction else "left")
        self.render_mode = None

    def _setup(self, direction, scenario=None):
        sc = dict(self._sc if scenario is None else scenario)
        sc["turn_direction"] = direction
        self._current_direction = direction
        self.scenario = build_scenario(sc)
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
        self._x = self.rng.uniform(-noise, noise)
        self._y = self.rng.uniform(-noise, noise)
        self._yaw = self.rng.uniform(-noise, noise)
        self._v = self.idle_speed if self.steer_only else 0.0
        self._steer = 0.0
        self._throttle = 0.0
        self._prev_steer = 0.0
        self._prev_s = 0.0
        self._step = 0
        self.pi = PISpeedController(**self._pi_kw)
        if self.hastar is not None:
            goal = (self.path[-1][0], self.path[-1][1], self.path_yaw[-1])
            plan = self.hastar.plan((self._x, self._y, self._yaw), goal, self.cones)
            if plan is not None:
                self.expert_path = np.ascontiguousarray(plan[:, :2])
        return self._obs(), {}

    def _cone_ego(self):
        return to_ego_frame(self.cones, np.array([self._x, self._y]), self._yaw)

    def _obs(self):
        cone_ego = self._cone_ego()
        if self.steer_only:
            ego_state = np.array([self._v / self.v_max, self._steer], dtype=np.float32)
        else:
            ego_state = np.array(
                [self._v / self.v_max, self._steer, self._throttle], dtype=np.float32
            )
        return build_observation(cone_ego, ego_state, self.rng, self.cfg.get("sensor", {}))

    def expert_action(self):
        steer = self.pp.steer(self.expert_path, np.array([self._x, self._y]), self._yaw)
        if self.steer_only:
            return np.array([steer], dtype=np.float32)
        throttle = self.pi.control(self._v)
        return np.array([steer, throttle], dtype=np.float32)

    def _check_collision(self):
        d = np.linalg.norm(self.cones - np.array([self._x, self._y]), axis=1)
        return bool(np.any(d < self.collision_dist))

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.steer_only:
            steer, throttle = float(action[0]), 0.0
        else:
            steer, throttle = float(action[0]), float(action[1])
        self._steer, self._throttle = steer, throttle

        delta = steer * self.max_steer_angle
        if self.steer_only:
            self._v = float(self.idle_speed)
        else:
            a = throttle * self.max_accel
            self._v = float(np.clip(self._v + a * self.dt, 0.0, self.v_max))
        self._x += self._v * np.cos(self._yaw) * self.dt
        self._y += self._v * np.sin(self._yaw) * self.dt
        self._yaw += (self._v / self.wheelbase) * np.tan(delta) * self.dt

        s, lateral, tangent_yaw = project_to_path(
            self.path, np.array([self._x, self._y])
        )
        h_err = heading_error(tangent_yaw, self._yaw)
        collided = self._check_collision()

        rw = self.cfg.get("reward", {})
        v_target = self.idle_speed if self.steer_only else self.v_target
        r, comps = compute_reward(
            self._prev_s, s, lateral, h_err, self._v, v_target, collided,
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
            "speed": self._v,
            "reward_components": comps,
            "collided": collided,
        }
        return self._obs(), float(r), bool(done), False, info
