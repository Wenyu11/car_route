"""reward 单元测试。"""
from carroute.simulated.reward import check_termination, compute_reward


def _w():
    return dict(
        k_progress=1.0, k_lateral=1.0, k_heading=1.0, k_speed=1.0,
        k_smooth=0.1, k_collision=10.0, k_step=0.01,
    )


def test_progress_positive():
    r, comps = compute_reward(5.0, 6.0, 0.0, 0.0, 3.0, 3.0, False, 0.0, 0.0, _w())
    assert comps["progress"] == 1.0
    assert r > 0.9


def test_lateral_penalty():
    r1, c1 = compute_reward(5.0, 5.0, 0.0, 0.0, 3.0, 3.0, False, 0.0, 0.0, _w())
    r2, c2 = compute_reward(5.0, 5.0, 1.0, 0.0, 3.0, 3.0, False, 0.0, 0.0, _w())
    assert c2["lateral"] == -1.0
    assert r2 < r1


def test_collision_big_negative():
    r, comps = compute_reward(5.0, 5.0, 0.0, 0.0, 3.0, 3.0, True, 0.0, 0.0, _w())
    assert comps["collision"] == -10.0


def test_termination_success():
    cfg = {"goal_margin": 1.0, "max_lateral": 3.0}
    done, success, reason = check_termination(19.5, 0.0, False, 0, cfg, 20.0, 100)
    assert done and success and reason == "success"


def test_termination_collision():
    cfg = {"goal_margin": 1.0, "max_lateral": 3.0}
    done, success, reason = check_termination(5.0, 0.0, True, 0, cfg, 20.0, 100)
    assert done and not success and reason == "collision"


def test_termination_off_course():
    cfg = {"goal_margin": 1.0, "max_lateral": 3.0}
    done, success, reason = check_termination(5.0, 4.0, False, 0, cfg, 20.0, 100)
    assert done and not success and reason == "off_course"


def test_termination_timeout():
    cfg = {"goal_margin": 1.0, "max_lateral": 3.0}
    done, success, reason = check_termination(5.0, 0.0, False, 100, cfg, 20.0, 100)
    assert done and not success and reason == "timeout"
