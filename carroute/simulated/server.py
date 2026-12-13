"""CARLA 世界装配：连接、同步模式、生成 ego 车 / 锥桶 / 碰撞传感器。

未安装 CARLA 时 import 会失败——这是预期，装好 CARLA 0.9.15 后再使用。
"""
import time

import carla
import numpy as np

from carroute.simulated.carla_backend import world_to_carla, yaw_to_carla_deg

CONE_BPS = [
    "static.prop.trafficcone01",
    "static.prop.trafficcone02",
    "static.prop.trafficcone",
]


class CarlaWorld:
    def __init__(self, host="127.0.0.1", port=2000, timeout=20.0,
                 town="Town04", dt=0.1, ready_timeout=300.0, use_sync=False):
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        # 默认地图已在 DefaultEngine.ini 设为 Town04；load_world 在 0.9.15 有
        # 空 RuntimeError bug 且会触发世界重载，故改用 get_world 轮询等待就绪。
        self.world = self._get_world_ready(town, ready_timeout)
        self.dt = dt
        self.synchronous = False
        # 0.9.15 cp39 客户端 apply_settings 会抛空 RuntimeError 并触发世界重载
        # （actors 归零、~20s 才恢复），因此默认纯异步模式，绝不调用 apply_settings。
        if use_sync:
            try:
                settings = self.world.get_settings()
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = dt
                self.world.apply_settings(settings)
                self.synchronous = True
            except Exception as e:  # noqa: BLE001 - cp39 wheel apply_settings 空 RuntimeError
                print(f"[server] apply_settings 失败，退回异步模式: {e!r}")
        self.bplib = self.world.get_blueprint_library()
        self.actors = []
        self.vehicle = None
        self.cones = []
        self.collision = None
        self.collision_flag = False
        self.camera = None
        self.latest_frame = None

    def _get_world_ready(self, town, ready_timeout):
        """get_world() 在世界就绪前会抛空 RuntimeError；轮询直到返回含 actor 的世界。"""
        deadline = time.time() + ready_timeout
        last_err = None
        while time.time() < deadline:
            try:
                world = self.client.get_world()
                if world is not None:
                    actors = world.get_actors()
                    if len(actors) > 0:
                        return world
            except Exception as e:  # noqa: BLE001 - CARLA 抛空 RuntimeError
                last_err = e
            time.sleep(2.0)
        raise RuntimeError(f"CARLA 世界未就绪 (town={town}): {last_err}")

    def spawn_vehicle(self, x, y, z=0.3, yaw=0.0, blueprint="vehicle.tesla.model3"):
        bp = self.bplib.find(blueprint)
        bp.set_attribute("role_name", "hero")
        loc = carla.Location(*world_to_carla(x, y, z))
        rot = carla.Rotation(pitch=0.0, yaw=yaw_to_carla_deg(yaw), roll=0.0)
        self.vehicle = self.world.spawn_actor(bp, carla.Transform(loc, rot))
        self.actors.append(self.vehicle)
        return self.vehicle

    def spawn_cones(self, points):
        bp = self._find_cone_bp()
        for (x, y) in points:
            loc = carla.Location(*world_to_carla(x, y, 0.0))
            cone = self.world.spawn_actor(bp, carla.Transform(loc, carla.Rotation()))
            self.actors.append(cone)
            self.cones.append(cone)
        return self.cones

    def _find_cone_bp(self):
        for name in CONE_BPS:
            try:
                return self.bplib.find(name)
            except IndexError:
                continue
        raise RuntimeError("未找到锥桶蓝图: " + ", ".join(CONE_BPS))

    def attach_collision(self):
        bp = self.bplib.find("sensor.other.collision")
        self.collision = self.world.spawn_actor(
            bp, carla.Transform(), attach_to=self.vehicle
        )
        self.actors.append(self.collision)
        self.collision_flag = False
        self.collision.listen(self._on_collision)

    def _on_collision(self, event):
        self.collision_flag = True

    def attach_topdown_camera(self, height=12.0, pitch=-90.0, fov=90.0,
                              image_size=(640, 640)):
        """在 ego 车正上方挂俯视 RGB 相机，实时把最新帧存到 self.latest_frame。

        pitch=-90 表示镜头竖直朝下（纯俯视/鸟瞰）；height 为相对车顶的相机高度。
        相机随车前进/转向移动，帧为真实路面渲染（含道路标线、锥桶、车辆）。
        """
        bp = self.bplib.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(int(image_size[0])))
        bp.set_attribute("image_size_y", str(int(image_size[1])))
        bp.set_attribute("fov", str(float(fov)))
        cam_tf = carla.Transform(
            carla.Location(z=float(height)),
            carla.Rotation(pitch=float(pitch), yaw=0.0, roll=0.0),
        )
        self.camera = self.world.spawn_actor(bp, cam_tf, attach_to=self.vehicle)
        self.actors.append(self.camera)
        self.latest_frame = None
        self.camera.listen(self._on_camera_image)
        return self.camera

    def _on_camera_image(self, image):
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        # CARLA RGB 相机的 raw_data 是 BGRA，取 R/G/B 通道反转为 RGB 存盘。
        self.latest_frame = arr[:, :, [2, 1, 0]].copy()

    def tick(self):
        if self.synchronous:
            self.world.tick()
            try:
                self.world.wait_for_tick()
            except Exception:
                pass
        else:
            # 异步模式：等待下一帧推进物理；0.9.15 cp39 客户端 wait_for_tick
            # 偶发空 RuntimeError，失败时退回真实时间 sleep 一帧。
            try:
                self.world.wait_for_tick()
            except Exception:
                time.sleep(self.dt)

    def clear_actors(self):
        """清理本集生成的所有 actor（车辆/锥桶/碰撞传感器），保留 world 连接。"""
        for a in self.actors:
            try:
                if a.is_alive:
                    a.destroy()
            except Exception:  # noqa: BLE001 - 已销毁的 actor 再 destroy 会抛空 RuntimeError
                pass
        self.actors = []
        self.vehicle = None
        self.cones = []
        self.collision = None
        self.collision_flag = False
        self.camera = None
        self.latest_frame = None

    def destroy(self):
        self.clear_actors()
        if self.synchronous:
            try:
                settings = self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)
            except Exception:  # noqa: BLE001 - 异步模式下 apply_settings 会抛空 RuntimeError
                pass
