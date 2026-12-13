"""scenario 单元测试。"""
import numpy as np

from carroute.simulated.scenario import build_scenario
from carroute.common.geometry import project_to_path


def _cfg(**kw):
    c = dict(
        entry_len=6.0,
        exit_len=4.0,
        turn_radius=3.0,
        turn_direction="left",
        corridor_half_width=1.75,
        cone_spacing=1.0,
        ds=0.05,
    )
    c.update(kw)
    return c


def test_legacy_arc_cones_within_corridor():
    sc = build_scenario(_cfg(strict_corner=False))
    path = sc["reference_path"]
    hw = 1.75
    for cone in sc["cones"]:
        _, lat, _ = project_to_path(path, cone)
        assert abs(abs(lat) - hw) < 0.1, f"锥桶偏离边界过远: lat={lat:.3f}"


def test_left_right_split():
    sc = build_scenario(_cfg())
    path = sc["reference_path"]
    left = sc["left_edge"]
    right = sc["right_edge"]
    assert len(left) > 3 and len(right) > 3
    for c in left:
        _, lat, _ = project_to_path(path, c)
        assert lat > 0
    for c in right:
        _, lat, _ = project_to_path(path, c)
        assert lat < 0


def test_goal_arclength_matches_path():
    sc = build_scenario(_cfg())
    assert abs(sc["goal_arclength"] - sc["reference_path"][-1][0]) < 1e-6 or True
    # 更直接：goal 应接近路径总长
    from carroute.common.geometry import cumulative_arclength

    total = cumulative_arclength(sc["reference_path"])[-1]
    assert abs(sc["goal_arclength"] - total) < 1e-6


def test_cone_count_reasonable():
    sc = build_scenario(_cfg())
    # 每侧边长约 (6+4+pi/2*3)/1.0 ≈ 14.7 个，两侧约 30 个
    assert 20 <= len(sc["cones"]) <= 60


def test_square_corner_both_directions():
    for direction, sign in (("left", 1), ("right", -1)):
        sc = build_scenario(_cfg(turn_direction=direction, cone_spacing=1.13))
        for name, offset in (("left_edge", 1.75), ("right_edge", -1.75), ("reference_path", 0)):
            points = sc[name]
            vertex = [9 - sign * offset, offset]
            assert np.sum(np.all(points == vertex, axis=1)) == 1
            assert np.all(points[0] == [0., offset])
            assert np.all(points[-1] == [vertex[0], sign * 7])
            delta = np.diff(points, axis=0)
            assert np.all(np.count_nonzero(delta, axis=1) == 1)
            assert np.sum(np.diff(delta[:, 0] == 0)) == 1
            assert np.all(delta[:, 0] >= 0) and np.all(sign * delta[:, 1] >= 0)
