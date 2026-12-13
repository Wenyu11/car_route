"""Reusable geometry helpers for route builders."""
import numpy as np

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
