"""reference_path 单元测试。"""
import numpy as np

from carroute.simulated.reference_path import build_reference_path
from carroute.common.geometry import cumulative_arclength


def test_left_turn_geometry():
    entry, R, exit_ = 5.0, 3.0, 4.0
    path, yaw = build_reference_path(entry, R, "left", exit_, ds=0.05)

    # 起点
    assert np.allclose(path[0], [0.0, 0.0], atol=1e-9)
    # 起点航向 0
    assert abs(yaw[0]) < 1e-6
    # 终点航向 +pi/2
    assert abs(yaw[-1] - np.pi / 2.0) < 1e-2
    # 终点坐标 (entry+R, R+exit)
    assert np.allclose(path[-1], [entry + R, R + exit_], atol=0.05)
    # 总长 ≈ entry + (pi/2)R + exit
    total = cumulative_arclength(path)[-1]
    expect = entry + (np.pi / 2.0) * R + exit_
    assert abs(total - expect) < 0.05


def test_right_turn_geometry():
    entry, R, exit_ = 5.0, 3.0, 4.0
    path, yaw = build_reference_path(entry, R, "right", exit_, ds=0.05)
    assert abs(yaw[-1] - (-np.pi / 2.0)) < 1e-2
    assert np.allclose(path[-1], [entry + R, -(R + exit_)], atol=0.05)


def test_sampling_density():
    path, yaw = build_reference_path(5.0, 3.0, "left", 4.0, ds=0.1)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert seg.max() < 0.11  # 采样分辨率不超过 ds 一点
