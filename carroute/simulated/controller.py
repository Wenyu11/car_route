"""专家控制器：纯跟踪（pure-pursuit）+ PI 速度控制。

用于采集 BC 示范数据。输出与策略动作空间一致：steer ∈ [-1,1]、
throttle/brake ∈ [-1,1]（>0 油门、<0 刹车）。
"""
import numpy as np

from carroute.common.geometry import cumulative_arclength, project_to_path


class PurePursuitController:
    def __init__(self, lookahead=2.5, wheelbase=2.5, max_steer_angle=0.6):
        self.lookahead = lookahead
        self.wheelbase = wheelbase
        self.max_steer_angle = max_steer_angle  # 物理最大转向角 (rad)

    def steer(self, path, ego_pos, ego_yaw):
        """纯跟踪计算转向命令，输出 [-1,1]（-1=右满舵, +1=左满舵）。

        归一化口径：delta / max_steer_angle，与环境的 steer*max_steer_angle 成对。
        """
        path = np.asarray(path, dtype=np.float64)
        s, lateral, _ = project_to_path(path, ego_pos)
        sarr = cumulative_arclength(path)
        target = s + self.lookahead
        idx = int(np.searchsorted(sarr, target))
        idx = min(idx, len(path) - 1)
        target_pt = path[idx]

        f = np.array([np.cos(ego_yaw), np.sin(ego_yaw)])
        l = np.array([-np.sin(ego_yaw), np.cos(ego_yaw)])
        d = target_pt - np.asarray(ego_pos, dtype=np.float64)
        x = float(d @ f)
        y = float(d @ l)
        L2 = x * x + y * y
        if L2 < 1e-6:
            return 0.0
        curvature = 2.0 * y / L2
        delta = np.arctan(self.wheelbase * curvature)
        return float(np.clip(delta / self.max_steer_angle, -1.0, 1.0))


class PISpeedController:
    def __init__(self, target_speed=3.0, kp=1.0, ki=0.1, dt=0.1, max_u=1.0):
        self.target = target_speed
        self.kp = kp
        self.ki = ki
        self.dt = dt
        self.max_u = max_u
        self.integral = 0.0

    def control(self, speed):
        """返回 throttle/brake 组合值 ∈ [-1,1]。"""
        err = self.target - speed
        self.integral = float(np.clip(self.integral + err * self.dt, -2.0, 2.0))
        u = self.kp * err + self.ki * self.integral
        return float(np.clip(u, -self.max_u, self.max_u))
