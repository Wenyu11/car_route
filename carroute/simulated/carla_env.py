"""CARLA 后端环境：镜像 KinematicEnv 接口，物理/渲染用 CARLA。

「感知已处理」前提下，锥桶坐标直接由已知 world 坐标变换到 ego 系（可叠加噪声），
不挂激光雷达。碰撞用 collision 传感器 + 几何距离双判。

未安装 CARLA 时本模块 import 失败——装好 CARLA 0.9.15 后使用。
"""
from contextlib import contextmanager

import numpy as np
import carla

from carroute.common.geometry import normalize_angle
from carroute.simulated.base import RouteEnv
from carroute.simulated.carla_backend import carla_to_world, carla_yaw_to_world_rad


class CarRouteEnv(RouteEnv):
    def __init__(self, config=None, seed=None, host="127.0.0.1", port=2000, town="Town04"):
        super().__init__(config, seed)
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

    def _spawn(self, sx, sy, syaw):
        self._ensure_world()
        self._world.clear_actors()
        c, s = np.cos(self._origin_yaw), np.sin(self._origin_yaw)
        px = self._origin[0] + c * sx - s * sy
        py = self._origin[1] + s * sx + c * sy
        pyaw = self._origin_yaw + syaw
        self._world.spawn_vehicle(
            px, py, z=self.vehicle.spawn_z, yaw=pyaw, blueprint=self.vehicle.carla_blueprint
        )
        self._world.spawn_cones(self._scenario_to_planner(self.cones) + self._origin)
        self._world.attach_collision()

    def _after_reset(self):
        self._world.tick()

    def ego_pose(self):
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

    def speed(self):
        v = self._world.vehicle.get_velocity()
        self._vertical_speed = float(v.z)
        if self.cfg.get("carla", {}).get("planar_speed", False):
            return float(np.hypot(v.x, v.y))
        return float(np.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2))

    # Private aliases for old experiment scripts.
    _ego_pose = ego_pose
    _speed = speed

    def _advance(self, steer, throttle):
        # planner +steer = 左转（CCW），CARLA +steer = 右转（CW）→ 取反。
        ctrl = carla.VehicleControl(
            throttle=max(0.0, throttle),
            steer=-steer,
            brake=max(0.0, -throttle),
        )
        self._world.vehicle.apply_control(ctrl)
        self._world.tick()

    def _collision(self, x, y):
        return self._world.collision_flag or super()._collision(x, y)

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        info["vertical_speed"] = self._vertical_speed
        return obs, reward, done, truncated, info

    @property
    def road_height(self):
        return self._world.vehicle.get_location().z

    @contextmanager
    def evaluation_session(self, watch=False):
        """Validate the live server, restore spectator even after a failed episode."""
        self._ensure_world()
        world = self._world.world
        if world.get_map().name.split("/")[-1] != self._town or world.get_settings().synchronous_mode:
            raise RuntimeError(f"Start an asynchronous {self._town} instance")
        previous = world.get_spectator().get_transform() if watch else None
        try:
            yield self._world.client.get_server_version()
        finally:
            if previous is not None:
                world.get_spectator().set_transform(previous)

    def follow_vehicle(self):
        t = self._world.vehicle.get_transform()
        location = t.location - t.get_forward_vector() * 4.5 + carla.Location(z=9.5)
        camera = carla.Transform(location, carla.Rotation(pitch=-49, yaw=t.rotation.yaw))
        self._world.world.get_spectator().set_transform(camera)

    def attach_topdown_camera(self, **kwargs):
        return self._world.attach_topdown_camera(**kwargs)

    @property
    def latest_frame(self):
        return self._world.latest_frame

    def close(self):
        if self._world is not None:
            self._world.destroy()
            self._world = None
