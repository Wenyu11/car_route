"""controller (纯跟踪 + PI 速度) 单元测试。"""
import numpy as np

from carroute.simulated.controller import PISpeedController, PurePursuitController
from carroute.simulated.reference_path import build_reference_path


def test_pure_pursuit_straight_centered():
    pp = PurePursuitController(lookahead=2.5)
    path = np.array([[0.0, 0.0], [20.0, 0.0]])
    steer = pp.steer(path, np.array([0.0, 0.0]), 0.0)
    assert abs(steer) < 1e-6


def test_pure_pursuit_left_curve():
    pp = PurePursuitController(lookahead=2.5)
    path, _ = build_reference_path(6.0, 3.0, "left", 4.0, ds=0.05)
    # 在圆弧入口附近，目标点应在左侧 -> 左转(正)
    steer = pp.steer(path, np.array([6.0, 0.0]), 0.0)
    assert steer > 0.05


def test_pure_pursuit_right_curve():
    pp = PurePursuitController(lookahead=2.5)
    path, _ = build_reference_path(6.0, 3.0, "right", 4.0, ds=0.05)
    steer = pp.steer(path, np.array([6.0, 0.0]), 0.0)
    assert steer < -0.05


def test_pi_speed_below_target_throttles():
    pi = PISpeedController(target_speed=3.0, kp=1.0, ki=0.0)
    u = pi.control(1.0)
    assert u > 0


def test_pi_speed_above_target_brakes():
    pi = PISpeedController(target_speed=3.0, kp=1.0, ki=0.0)
    u = pi.control(5.0)
    assert u < 0
