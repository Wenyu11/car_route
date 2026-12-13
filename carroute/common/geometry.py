"""2D 几何工具（纯 numpy，无 CARLA 依赖）。

坐标系约定（右手系、标准数学约定）：
  - 世界系：x = 东, y = 北。
  - 航向 yaw 单位弧度，逆时针为正，0 = +x。
  - ego 系：x = 前进方向, y = 左侧为正（ISO 8855）。
  - forward = (cos yaw, sin yaw)；left = (-sin yaw, cos yaw)。

CARLA 层（env/server）负责把 CARLA 的左手系（x 前、y 右、z 上）转换成此约定后再调用本模块。
"""
import numpy as np


def normalize_angle(a):
    """把角度归一化到 [-pi, pi)。"""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def forward_vector(yaw):
    yaw = float(yaw)
    return np.array([np.cos(yaw), np.sin(yaw)])


def left_vector(yaw):
    yaw = float(yaw)
    return np.array([-np.sin(yaw), np.cos(yaw)])


def to_ego_frame(points, ego_pos, ego_yaw):
    """世界系点 (N,2) -> ego 系 (x 前, y 左)。"""
    points = np.asarray(points, dtype=np.float64)
    ego_pos = np.asarray(ego_pos, dtype=np.float64)
    d = points - ego_pos
    f = forward_vector(ego_yaw)
    l = left_vector(ego_yaw)
    x = d @ f
    y = d @ l
    return np.stack([x, y], axis=-1)


def heading_error(path_yaw, ego_yaw):
    return normalize_angle(float(path_yaw) - float(ego_yaw))


def cumulative_arclength(path):
    """折线累计弧长，从 0 开始，返回 (N,)。"""
    path = np.asarray(path, dtype=np.float64)
    if len(path) == 0:
        return np.array([])
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def project_to_path(path, point):
    """把点投影到折线上。

    返回 (arc_length, signed_lateral_offset, tangent_yaw)。
    lateral 符号：路径前进方向左侧为正。
    """
    path = np.asarray(path, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    n = len(path)
    if n < 2:
        return 0.0, 0.0, 0.0
    best = None
    for i in range(n - 1):
        a = path[i]
        b = path[i + 1]
        ab = b - a
        L2 = ab @ ab
        t = float(np.clip(((point - a) @ ab) / L2, 0.0, 1.0)) if L2 > 1e-12 else 0.0
        proj = a + t * ab
        dist = float(np.linalg.norm(point - proj))
        if best is None or dist < best[0]:
            best = (dist, i, t)
    _, i, t = best
    a = path[i]
    b = path[i + 1]
    ab = b - a
    seg_yaw = float(np.arctan2(ab[1], ab[0]))
    tangent = np.array([np.cos(seg_yaw), np.sin(seg_yaw)])
    left = np.array([-np.sin(seg_yaw), np.cos(seg_yaw)])
    proj = a + t * ab
    lateral = float((point - proj) @ left)
    s = float(cumulative_arclength(path)[i] + t * np.linalg.norm(ab))
    return s, lateral, seg_yaw
