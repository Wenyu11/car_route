"""锥桶直角转弯赛道生成（纯 numpy，无 CARLA 依赖）。

给定参考中心线 + 走廊半宽，在中心线左右两侧按统一间距摆放锥桶，
构成 90° 直角弯道走廊（类似科目二「直角转弯」）。
"""
import numpy as np

from carroute.simulated.reference_path import build_reference_path
from carroute.common.geometry import cumulative_arclength


def offset_polyline(path, yaw, offset):
    """把折线沿法向偏移 offset 米（左正右负）。"""
    path = np.asarray(path, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64)
    left = np.stack([-np.sin(yaw), np.cos(yaw)], axis=1)
    return path + offset * left


def resample_uniform(points, spacing):
    """把折线按弧长均匀重采样，使相邻点间距约等于 spacing。"""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return points
    s = cumulative_arclength(points)
    total = float(s[-1])
    if total < 1e-9:
        return points[:1]
    n = max(2, int(round(total / spacing)) + 1)
    ss = np.linspace(0.0, total, n)
    x = np.interp(ss, s, points[:, 0])
    y = np.interp(ss, s, points[:, 1])
    return np.stack([x, y], axis=1)


def _square_edge(x, y, sign, offset, spacing):
    # Sample each arm separately to retain the exact vertex even at coarse spacing.
    corner = [x - sign * offset, offset]
    incoming = resample_uniform([[0., offset], corner], spacing)
    outgoing = resample_uniform([corner, [corner[0], sign * y]], spacing)
    return np.vstack((incoming[:-1], outgoing))


def build_scenario(config):
    """生成锥桶直角转弯赛道。

    config 必需键:
      entry_len, exit_len, turn_radius, turn_direction ('left'/'right'),
      corridor_half_width, cone_spacing
    可选键: ds (默认 0.1)

    返回 dict:
      reference_path (N,2), tangent_yaw (N,), cones (M,2),
      left_edge (Ml,2), right_edge (Mr,2),
      entry_pose (x,y,yaw), goal_arclength (float)
    """
    ds = float(config.get("ds", 0.1))
    entry_len = float(config["entry_len"])
    exit_len = float(config["exit_len"])
    turn_radius = float(config["turn_radius"])
    turn_direction = config["turn_direction"]
    hw = float(config["corridor_half_width"])
    cone_spacing = float(config["cone_spacing"])

    assert turn_direction in ("left", "right")
    if config.get("strict_corner", True):
        # Preserve legacy endpoints. The old radius is only a straight length
        # extension here. Neither boundary nor the centerline contains an arc.
        x, y = entry_len + turn_radius, exit_len + turn_radius
        if min(x, y) <= hw or min(hw, ds, cone_spacing) <= 0:
            raise ValueError("Invalid dimensions for a square corner")
        sign = 1 if turn_direction == "left" else -1
        path = _square_edge(x, y, sign, 0., ds)
        yaw = np.where(path[:, 0] == x, sign * np.pi / 2, 0.)
        left_edge = _square_edge(x, y, sign, hw, cone_spacing)
        right_edge = _square_edge(x, y, sign, -hw, cone_spacing)
    else:
        if turn_radius <= hw + 0.5:
            raise ValueError("Arc radius too small")
        path, yaw = build_reference_path(entry_len, turn_radius, turn_direction, exit_len, ds=ds)
        left_edge = resample_uniform(offset_polyline(path, yaw, +hw), cone_spacing)
        right_edge = resample_uniform(offset_polyline(path, yaw, -hw), cone_spacing)
    cones = np.vstack([left_edge, right_edge])

    entry_pose = np.array([float(path[0, 0]), float(path[0, 1]), 0.0])
    goal_arclength = float(cumulative_arclength(path)[-1])

    return {
        "reference_path": path,
        "tangent_yaw": yaw,
        "cones": cones,
        "left_edge": left_edge,
        "right_edge": right_edge,
        "entry_pose": entry_pose,
        "goal_arclength": goal_arclength,
    }
