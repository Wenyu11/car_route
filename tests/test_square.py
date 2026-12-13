"""Regression checks for the square-corner policy and geometry observations."""
import tempfile
from pathlib import Path

import numpy as np
import torch

from carroute.common.config import load_config
from carroute.common.geometry import to_ego_frame
from carroute.model.square import actor, corner_pose, load_actor, predict, save_actor
from carroute.simulated.scenario import build_scenario
from carroute.simulated.square import SquareEnv, teacher


def test_corner_pose_and_mirror():
    cfg = load_config("configs/square.yaml")["scenario"]
    model = load_actor("checkpoints/square/ppo.npz")
    actions = []
    for direction, sign in (("left", 1), ("right", -1)):
        sc = build_scenario(dict(cfg, turn_direction=direction))
        for xy, yaw in (([.05, -.02], .04), ([9., .2], .4), ([11., 7.], 1.57)):
            edges = [to_ego_frame(sc[name], [xy[0], sign * xy[1]], sign * yaw)
                     for name in ("left_edge", "right_edge")]
            pose, detected = corner_pose(*edges)
            assert detected == sign
            assert np.allclose(pose, [xy[0] - 11., xy[1], yaw])
            actions.append(predict(model, *edges))
    assert np.allclose(actions[:3], -np.array(actions[3:]))
    assert actions[1] > .2


def test_square_seed_and_rollout():
    env = SquareEnv(load_config("configs/square.yaml"))
    obs, _ = env.reset(seed=873)
    again, _ = env.reset(seed=873)
    assert np.array_equal(obs, again)
    for i in range(230):
        u = teacher(env.pose)
        assert abs(u) <= 1
        obs, reward, done, timeout, info = env.step([u])
        assert env.observation_space.contains(obs) and np.isfinite(reward)
        if done or timeout:
            assert isinstance(info["success"], bool)
            return
    raise AssertionError("Missing episode boundary")


def test_square_weights_roundtrip():
    with tempfile.TemporaryDirectory() as path:
        net = actor()
        weights = Path(path) / "test.npz"
        save_actor(net, weights)
        assert torch.equal(net(torch.eye(3)), load_actor(weights)(torch.eye(3)))
