"""CARLA 后端环境：镜像 KinematicEnv 接口，物理/渲染用 CARLA。

「感知已处理」前提下，锥桶坐标直接由已知 world 坐标变换到 ego 系（可叠加噪声），
不挂激光雷达。碰撞用 collision 传感器 + 几何距离双判。

未安装 CARLA 时本模块 import 失败——装好 CARLA 0.9.15 后使用。
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import carla

from carroute.simulated.carla_backend import carla_to_world, carla_yaw_to_world_rad
from carroute.simulated.reward import check_termination, compute_reward
from carroute.simulated.scenario import build_scenario
from carroute.simulated.scenarios import episode_layout
from carroute.simulated.sensor import build_observation
from carroute.simulated.controller import PISpeedController, PurePursuitController
from carroute.simulated.vehicle import vehicle_from_config
from carroute.common.geometry import heading_error, normalize_angle, project_to_path, to_ego_frame
from carroute.planning.hybrid_astar import HybridAStarPlanner


class CarRouteEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config=None, seed=None,
                 host="127.0.0.1", port=2000, town="Town04"):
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

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "bev": spaces.Box(0.0, 1.0, shape=(1, self.bev_h, self.bev_w), dtype=np.float32),
            "state": spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        })

        self.rng = np.random.default_rng(seed)
        self._host, self._port, self._town = host, port, town
        # 场景坐标系原点在 CARLA 世界中的位置（Town04 原点 (0,0) 是建筑，需偏移到可行驶空地）。
        spawn_cfg = self.cfg.get("carla", {}).get("spawn_origin", {})
        self._origin = np.array(
            [spawn_cfg.get("x", 0.0), spawn_cfg.get("y", 0.0)], dtype=np.float64
        )
        # 场景系相对规划系的旋转角（规划系 CCW 弧度）。场景系 +x 轴指向规划系 yaw=origin_yaw 方向。
        self._origin_yaw = float(np.radians(spawn_cfg.get("yaw", 0.0)))
        self._world = None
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

    def _scenario_to_planner(self, points):
        """场景系点 (N,2) → 规划系（绕 origin 旋转 origin_yaw，不平移）。"""
        c, s = np.cos(self._origin_yaw), np.sin(self._origin_yaw)
        return np.stack(
            [c * points[:, 0] - s * points[:, 1],
             s * points[:, 0] + c * points[:, 1]], axis=1
        )

    def _ensure_world(self):
        if self._world is None:
            from carroute.simulated.server import CarlaWorld

            carla_cfg = self.cfg.get("carla", {})
            self._world = CarlaWorld(
                self._host, self._port, dt=self.dt, town=self._town,
                use_sync=bool(carla_cfg.get("use_sync", False)),
            )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        scenario, noise = episode_layout(self.cfg, self.rng, options)
        self._setup(scenario["turn_direction"], scenario)
        self._ensure_world()
        self._world.clear_actors()  # 清理上一集残留（保留 world 连接，复用）

        # 车辆初始位姿在「场景系」原点附近，绕 origin 旋转到规划系，再映射到 CARLA。
        sx = self.rng.uniform(-noise, noise)
        sy = self.rng.uniform(-noise, noise)
        syaw = self.rng.uniform(-noise, noise)
        c, s = np.cos(self._origin_yaw), np.sin(self._origin_yaw)
        px = self._origin[0] + c * sx - s * sy
        py = self._origin[1] + s * sx + c * sy
        pyaw = self._origin_yaw + syaw
        self._world.spawn_vehicle(
            px, py, z=self.vehicle.spawn_z, yaw=pyaw, blueprint=self.vehicle.carla_blueprint
        )
        self._world.spawn_cones(self._scenario_to_planner(self.cones) + self._origin)
        self._world.attach_collision()

        self._steer, self._throttle = 0.0, 0.0
        self._prev_steer = 0.0
        self._prev_s = 0.0
        self._step = 0
        self.pi = PISpeedController(**self._pi_kw)
        if self.hastar is not None:
            goal = (self.path[-1][0], self.path[-1][1], self.path_yaw[-1])
            plan = self.hastar.plan((sx, sy, syaw), goal, self.cones)
            if plan is not None:
                self.expert_path = np.ascontiguousarray(plan[:, :2])
        self._world.tick()
        return self._obs(), {}

    def _ego_pose(self):
        t = self._world.vehicle.get_transform()
        x, y, z = carla_to_world(t.location.x, t.location.y, t.location.z)
        yaw = carla_yaw_to_world_rad(t.rotation.yaw)
        # 规划系（原点平移后）→ 场景系（绕 origin 反向旋转 origin_yaw）。
        dx, dy = x - self._origin[0], y - self._origin[1]
        c, s = np.cos(-self._origin_yaw), np.sin(-self._origin_yaw)
        sx = c * dx - s * dy
        sy = s * dx + c * dy
        syaw = normalize_angle(yaw - self._origin_yaw)
        return sx, sy, syaw

    def _speed(self):
        v = self._world.vehicle.get_velocity()
        self._vertical_speed = float(v.z)
        if self.cfg.get("carla", {}).get("planar_speed", False):
            return float(np.hypot(v.x, v.y))
        return float(np.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2))

    def _cone_ego(self, x, y, yaw):
        return to_ego_frame(self.cones, np.array([x, y]), yaw)

    def _obs(self):
        x, y, yaw = self._ego_pose()
        cone_ego = self._cone_ego(x, y, yaw)
        v = self._speed()
        ego_state = np.array([v / self.v_max, self._steer, self._throttle], dtype=np.float32)
        return build_observation(cone_ego, ego_state, self.rng, self.cfg.get("sensor", {}))

    def expert_action(self):
        x, y, yaw = self._ego_pose()
        steer = self.pp.steer(self.expert_path, np.array([x, y]), yaw)
        throttle = self.pi.control(self._speed())
        return np.array([steer, throttle], dtype=np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        steer, throttle = float(action[0]), float(action[1])
        self._steer, self._throttle = steer, throttle

        # planner +steer = 左转（CCW），CARLA +steer = 右转（CW）→ 取反。
        ctrl = carla.VehicleControl(
            throttle=max(0.0, throttle),
            steer=-steer,
            brake=max(0.0, -throttle),
        )
        self._world.vehicle.apply_control(ctrl)
        self._world.tick()

        x, y, yaw = self._ego_pose()
        v = self._speed()
        s, lateral, tangent_yaw = project_to_path(self.path, np.array([x, y]))
        h_err = heading_error(tangent_yaw, yaw)
        collided = self._world.collision_flag or self._check_cone_hit(x, y)

        rw = self.cfg.get("reward", {})
        r, comps = compute_reward(
            self._prev_s, s, lateral, h_err, v, self.v_target, collided,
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
            "success": success, "reason": reason, "s": s, "lateral": lateral,
            "speed": v, "vertical_speed": self._vertical_speed, "reward_components": comps, "collided": collided,
        }
        return self._obs(), float(r), bool(done), False, info

    def _check_cone_hit(self, x, y):
        d = np.linalg.norm(self.cones - np.array([x, y]), axis=1)
        return bool(np.any(d < self.collision_dist))

    def close(self):
        if self._world is not None:
            self._world.destroy()
            self._world = None
