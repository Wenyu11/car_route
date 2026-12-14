"""Executable V1 extension contract shared by all registered models and scenarios."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from carroute.common.config import load_config
from carroute.data.trajectory import TrajectorySpec, examples
from carroute.eval.recorded import predict_drive
from carroute.model.registry import MODELS, create_model, load_model
from carroute.scenarios.contracts import check_episode, check_frames
from carroute.scenarios.registry import SCENARIOS, expert_frames, rollout


def test_registered_models():
    torch.set_num_threads(1)
    cfg = load_config("configs/four_wheel.yaml")
    spec = TrajectorySpec()
    sensor = cfg["sensor"]
    frames = expert_frames(cfg, 2000)
    sample = next(examples(frames, sensor, spec))
    bev = torch.as_tensor(sample.bev_history)[None].repeat(2, 1, 1, 1, 1)
    motion = torch.as_tensor(sample.motion)[None].repeat(2, 1, 1)
    for key in MODELS:
        net = create_model(key, sensor, spec)
        result = net(bev, motion)
        assert result.shape == (2, spec.steps, 2) and result.dtype == torch.float32
        result.square().mean().backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        with TemporaryDirectory() as d:
            path = Path(d) / "model.npz"
            net.eval().save(path)
            clone = load_model(path, sensor, spec)
            torch.testing.assert_close(clone(bev, motion), net(bev, motion))
            assert clone.architecture == key
            assert predict_drive(cfg, path, frames)["windows"] > 0
            for other in MODELS.keys() - {key}:
                with np.testing.assert_raises(ValueError):
                    create_model(other, sensor, spec).restore(path)
        with np.testing.assert_raises(ValueError):
            net(bev[:, :, :, :-1], motion)
        net.forecast = lambda x, m: torch.zeros((len(m), 1, 2))
        with np.testing.assert_raises(ValueError):
            net(bev, motion)
        net.forecast = lambda x, m: torch.full((len(m), spec.steps, 2), float("nan"))
        with np.testing.assert_raises(ValueError):
            net(bev, motion)
    with np.testing.assert_raises(ValueError):
        create_model("missing", sensor, spec)


def test_registered_scenarios():
    torch.set_num_threads(1)
    cfg = load_config("configs/four_wheel.yaml")
    spec = TrajectorySpec()
    net = load_model("checkpoints/four-wheel/trajectory.npz", cfg["sensor"], spec)
    for kind in SCENARIOS:
        cfg["scenario"]["kind"] = kind
        for sign in (1, -1):
            frames = expert_frames(cfg, 92000, replay_side=sign)
            assert frames == expert_frames(cfg, 92000, replay_side=sign)
            assert next(examples(frames, cfg["sensor"], spec)).future_xy.shape == (20, 2)
            ep = rollout(cfg, net, 92000, sign)
            assert ep["frames"][0]["rear_pose_dr"] == frames[0]["rear_pose_dr"]
            if kind == "short_range_corner_v1":
                for row in frames + ep["frames"]:
                    xy = np.asarray(row["cones_dr"]).reshape(-1, 2) - row["rear_pose_dr"][:2]
                    assert (np.linalg.norm(xy, axis=1) <= 9.).all()
            with np.testing.assert_raises(ValueError):
                check_episode(dict(ep, min_gap_m=0., reason="success"), 92000, sign)
            with np.testing.assert_raises(ValueError):
                check_episode(ep, 92000, -sign)
            with np.testing.assert_raises(ValueError):
                check_frames([dict(frames[0], target_deg={})] + frames[1:], 92000)
    cfg["scenario"]["kind"] = "missing"
    with np.testing.assert_raises(ValueError):
        expert_frames(cfg, 92000)
