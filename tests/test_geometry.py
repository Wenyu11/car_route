"""geometry 单元测试。"""
import numpy as np

from carroute.common.geometry import (
    heading_error,
    normalize_angle,
    project_to_path,
    to_ego_frame,
)


def test_normalize_angle():
    assert abs(normalize_angle(np.pi + 0.1) - (-np.pi + 0.1)) < 1e-9
    assert abs(normalize_angle(-np.pi - 0.1) - (np.pi - 0.1)) < 1e-9
    assert abs(normalize_angle(0.0)) < 1e-12


def test_to_ego_frame():
    # ego at origin, yaw 0 -> identity
    p = np.array([[1.0, 2.0], [-1.0, 3.0]])
    e = to_ego_frame(p, np.array([0.0, 0.0]), 0.0)
    assert np.allclose(e, p)

    # yaw = pi/2 (ego 朝北) -> 世界 +x(正东) 在 ego 右侧(-y)；世界 +y(正北) 在 ego 前方(+x)
    p2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    e2 = to_ego_frame(p2, np.array([0.0, 0.0]), np.pi / 2.0)
    assert np.allclose(e2[0], [0.0, -1.0], atol=1e-9)
    assert np.allclose(e2[1], [1.0, 0.0], atol=1e-9)


def test_heading_error():
    assert abs(heading_error(0.5, 0.2) - 0.3) < 1e-9
    assert abs(heading_error(0.1, -0.1) - 0.2) < 1e-9
    # wrap-around
    assert abs(heading_error(-3.0, 3.0) - normalize_angle(-6.0)) < 1e-9


def test_project_to_path():
    path = np.array([[0.0, 0.0], [10.0, 0.0]])
    s, lat, yaw = project_to_path(path, np.array([5.0, 2.0]))
    assert abs(s - 5.0) < 1e-9
    assert abs(lat - 2.0) < 1e-9  # 左正
    assert abs(yaw - 0.0) < 1e-9

    s, lat, yaw = project_to_path(path, np.array([5.0, -3.0]))
    assert abs(lat + 3.0) < 1e-9
