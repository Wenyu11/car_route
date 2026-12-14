import numpy as np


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
