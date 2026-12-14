"""Tests of the DR-only four-wheel scenario, including the sweep and steering limits."""
import math

import numpy as np

from carroute.common.config import load_config
from carroute.data.drives import load_drives
from carroute.eval.corner import run
from carroute.eval.four_wheel import infer_side
from carroute.scenarios.corner import layout
from carroute.simulated.four_wheel import FourWheelSteering, Twist, WHEELS


def config():
    return load_config("configs/four_wheel.yaml")


def test_wheel_geometry():
    car = FourWheelSteering.from_config(config()["vehicle"])
    for side, expected in [(1, [25, 18.131, -20, -14.354]), (-1, [-14.337, -20, 18.152, 25])]:
        state = car.lock(side)
        assert side*state.yaw > 0 and side*state.lateral < 0
        angles = car.angles(state)
        np.testing.assert_allclose(angles, expected, atol=.001)
        np.testing.assert_allclose(car.from_angles(angles), state, atol=1e-12)
        for (x, y), angle in zip(car.body.wheels(), angles):
            assert abs((1-y*state.yaw)*math.tan(math.radians(angle))-state.lateral-x*state.yaw) < 1e-10
    with np.testing.assert_raises(ValueError):
        car.from_angles([25., 25., -20., -20.])
    with np.testing.assert_raises(ValueError):
        car.from_angles([26.]*4)
    with np.testing.assert_raises(ValueError):
        car.check(Twist(np.nan, 0))


def test_front_only_axle_and_asymmetric_limits():
    cfg = config()["vehicle"]
    cfg.update(front_only=True, steering={k: cfg["steering"][k] for k in ("FL", "FR")})
    car = FourWheelSteering.from_config(cfg)
    for sign, maximum in [(1, 25.), (-1, 20.)]:
        state = car.lock(sign)
        radius = 3.4/math.tan(math.radians(maximum)) + 1.736/2
        np.testing.assert_allclose(state, (sign/radius, 0.), atol=1e-12)
        _, ramp, _ = car.step([0, 0, 0], Twist(), state, 1.5, .1)
        assert car.angles(ramp)[2:] == (0., 0.)
        assert abs(max(map(abs, car.angles(ramp))) - 3.) < 1e-8
    with np.testing.assert_raises(ValueError):
        car.check(Twist(0, .01))


def test_individual_slew_and_reversal():
    cfg = config()["vehicle"]
    cfg["steering"]["RR"].update(max_deg=17., rate_deg_s=8.)
    car = FourWheelSteering.from_config(cfg)
    assert abs(car.angles(car.lock(-1))[-1]-17.) < 1e-7
    state = Twist()
    pose = np.zeros(3)
    for target in (car.lock(1), car.lock(-1), Twist()):
        for _ in range(55):
            before = car.angles(state)
            pose, state, _ = car.step(pose, state, target, 1.5, .1)
            for a, b, limit in zip(before, car.angles(state), car.limits):
                assert abs(a-b) <= .1*limit.rate_deg_s+1e-8
                assert limit.min_deg-1e-8 <= b <= limit.max_deg+1e-8
        assert state == target
    cfg["steering"]["RL"]["rate_deg_s"] = 0
    with np.testing.assert_raises(ValueError):
        FourWheelSteering.from_config(cfg)


def test_crab_and_swept_collision():
    car = FourWheelSteering.from_config(config()["vehicle"])
    state = car.from_angles([10.]*4)
    pose, _, _ = car.step([0, 0, 0], state, state, 1., 2.)
    np.testing.assert_allclose(pose, [2., 2*math.tan(math.radians(10)), 0.], atol=1e-10)
    cone = np.array([[6., 0.]])
    end, _, gap = car.step([0, 0, 0], Twist(), Twist(), 1., 10., cone, .3)
    assert gap < 0 < car.body.gaps(cone, end, .3)[0]


def test_expert_and_direction():
    cfg = config()
    rows = load_drives(cfg, [], 2)
    for i, drive in enumerate(rows.values()):
        side = 1-2*i
        sc = cfg["scenario"]
        cones = layout(sc, 1000+i, side)
        half = abs(cones[0, 1])
        assert 4.6 <= -cones[0, 0]-half <= 5.3
        assert 4.75 <= 2*half <= 4.98
        assert np.all((np.abs(cones[:, 0]) == half) | (np.abs(cones[:, 1]) == half))
        assert abs(drive[3]["rear_pose_dr"][0]-cones[0, 0]) < 1e-9
        assert infer_side(np.asarray(drive[0]["cones_dr"]), np.zeros(3)) == side
        assert side*drive[-1]["rear_pose_dr"][1] >= sc["exit_len"]
        assert set(drive[0]) == {"rear_pose_dr", "cones_dr", "ts_us", "episode_id"}
    assert infer_side(np.empty((0, 2)), np.zeros(3)) == 0


def test_closed_loop_corners():
    import torch
    from carroute.data.trajectory import TrajectorySpec
    from carroute.model.trajectory import RearTrajectory
    torch.set_num_threads(1)
    cfg = config()
    cfg["scenario"].update(inner_length=[4.6]*2, half_width=[2.375]*2, start_jitter=0.)
    net = RearTrajectory(cfg["sensor"], TrajectorySpec()).restore("checkpoints/dr/trajectory.npz")
    for side in (1, -1):
        episode = run(cfg, net, 80011, side)
        assert episode["reason"] == "success", episode["reason"]
        frames = episode["frames"]
        assert "predicted_xy" in frames[3] and "predicted_xy" not in frames[2]
        angles = np.array([[f["wheel_deg"][key] for key in WHEELS] for f in frames])
        assert np.abs(np.diff(angles, axis=0)).max() <= 3.000001
        assert abs(angles[-1]).max() < 1e-8
        assert np.max(side*angles[:, :2]) > 19 and np.min(side*angles[:, 2:]) < -19
        assert episode["min_gap_m"] > 0
