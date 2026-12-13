"""纯 numpy 运动学自行车模型环境（离线可跑，用于 BC/RL/评估与冒烟测试）。

与后续 CARLA 后端实现同一 gymnasium 接口，CARLA 装好后切换后端即可。
动力学：自行车模型 x'=v·cos(yaw), y'=v·sin(yaw), yaw'=(v/L)·tan(δ)。
观测：{'bev': (1,H,W) 锥桶占据图, 'state': [v/vmax, steer, (throttle)]}。
动作：油门模式连续 [steer, throttle] ∈ [-1,1]；怠速转向-only 模式 [steer] ∈ [-1,1]。
怠速模式：env.idle_speed 设为 float 即启用——车速恒等于 idle_speed，动作仅 1 维转向角。
"""
import numpy as np

from carroute.simulated.base import RouteEnv


class KinematicEnv(RouteEnv):
    def __init__(self, config=None, seed=None):
        super().__init__(config, seed, fixed_speed=True)

    def _spawn(self, x, y, yaw):
        self._x, self._y, self._yaw = x, y, yaw
        self._v = self.idle_speed if self.steer_only else 0.0

    def ego_pose(self):
        return self._x, self._y, self._yaw

    def speed(self):
        return self._v

    def _advance(self, steer, throttle):
        delta = steer * self.max_steer_angle
        if self.steer_only:
            self._v = float(self.idle_speed)
        else:
            a = throttle * self.max_accel
            self._v = float(np.clip(self._v + a * self.dt, 0.0, self.v_max))
        self._x += self._v * np.cos(self._yaw) * self.dt
        self._y += self._v * np.sin(self._yaw) * self.dt
        self._yaw += (self._v / self.wheelbase) * np.tan(delta) * self.dt
