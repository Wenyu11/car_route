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
