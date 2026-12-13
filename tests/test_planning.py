"""Hybrid A* 规划器单元测试。"""
import math

import numpy as np

from carroute.planning.hybrid_astar import (
    HybridAStarPlanner,
    dubins_length,
    dubins_path,
    mod2pi,
)
from carroute.simulated.scenario import build_scenario


def _scenario():
    cfg = {
        "entry_len": 6.0, "exit_len": 4.0, "turn_radius": 5.0,
        "turn_direction": "left", "corridor_half_width": 2.5, "cone_spacing": 1.0,
    }
    return build_scenario(cfg)


def test_mod2pi_wraps():
    assert abs(mod2pi(-0.1) - (2 * math.pi - 0.1)) < 1e-9
    assert abs(mod2pi(2 * math.pi + 0.3) - 0.3) < 1e-9


def test_dubins_length_finite():
    L = dubins_length((0, 0, 0), (5, 5, math.pi / 2), 5.0)
    assert L > 0 and L < 1e6


def test_dubins_path_endpoint():
    s = (0.0, 0.0, 0.0)
    g = (5.0, 5.0, math.pi / 2.0)
    path = dubins_path(s, g, 5.0, step=0.05)
    assert path is not None
    assert len(path) > 2
    # 终点接近目标
    assert math.hypot(path[-1][0] - g[0], path[-1][1] - g[1]) < 0.3
    assert abs(mod2pi(path[-1][2] - g[2])) < 0.3
    # 起点正确
    assert math.hypot(path[0][0], path[0][1]) < 1e-6


def test_hybrid_astar_plans_clean_turn():
    sc = _scenario()
    path = sc["reference_path"]
    yaw = sc["tangent_yaw"]
    start = (path[0][0], path[0][1], yaw[0])
    goal = (path[-1][0], path[-1][1], yaw[-1])
    planner = HybridAStarPlanner()
    result = planner.plan(start, goal, sc["cones"])
    assert result is not None
    # 无碰
    for px, py, _ in result:
        assert np.all(np.linalg.norm(sc["cones"] - np.array([px, py]), axis=1)
                      >= planner.clearance - 1e-6)
    # 终点进入目标区域
    assert math.hypot(result[-1][0] - goal[0], result[-1][1] - goal[1]) < 0.6
    assert abs(mod2pi(result[-1][2] - goal[2])) < 0.5


def test_hybrid_astar_right_turn():
    cfg = {
        "entry_len": 6.0, "exit_len": 4.0, "turn_radius": 5.0,
        "turn_direction": "right", "corridor_half_width": 2.5, "cone_spacing": 1.0,
    }
    sc = build_scenario(cfg)
    path, yaw = sc["reference_path"], sc["tangent_yaw"]
    start = (path[0][0], path[0][1], yaw[0])
    goal = (path[-1][0], path[-1][1], yaw[-1])
    planner = HybridAStarPlanner()
    result = planner.plan(start, goal, sc["cones"])
    assert result is not None
    assert math.hypot(result[-1][0] - goal[0], result[-1][1] - goal[1]) < 0.6


def test_hybrid_astar_from_noisy_start():
    sc = _scenario()
    path, yaw = sc["reference_path"], sc["tangent_yaw"]
    # 带入口噪声的起点
    start = (0.05, -0.04, 0.03)
    goal = (path[-1][0], path[-1][1], yaw[-1])
    planner = HybridAStarPlanner()
    result = planner.plan(start, goal, sc["cones"])
    assert result is not None
    # 起点应回到起点附近
    assert math.hypot(result[0][0] - 0.05, result[0][1] + 0.04) < 1e-6
    assert math.hypot(result[-1][0] - goal[0], result[-1][1] - goal[1]) < 0.6


def test_hybrid_astar_no_path_when_blocked():
    # 用一圈锥桶把目标围死（起点在内圈外、目标在中心），规划应失败
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    obstacles = 2.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    planner = HybridAStarPlanner(clearance=0.5)
    # 起点紧贴围栏外（clearance=0.5，距障碍 2.0，安全），目标在中心（距障碍 2.0，也安全），
    # 但围栏半径 2.0、间隙 0.52 < 2*clearance=1.0，车体过不去
    start = (2.6, 0.0, math.pi)  # 朝内
    goal = (0.0, 0.0, 0.0)
    # 把围栏加厚到无缝隙：半径 1.5 到 2.5 之间铺满
    obs = []
    for r in np.arange(1.5, 2.6, 0.2):
        obs.append(r * np.stack([np.cos(angles), np.sin(angles)], axis=1))
    obs = np.vstack(obs)
    planner2 = HybridAStarPlanner(clearance=0.5)
    result = planner2.plan((3.0, 0.0, math.pi), (0.0, 0.0, 0.0), obs)
    assert result is None
