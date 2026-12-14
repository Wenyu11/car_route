"""Synthetic ten-Hz trajectories. These tests require no CAN data or files."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from carroute.common.config import load_config
from carroute.data.trajectory import TrajectorySpec, examples
from carroute.model.trajectory import RearTrajectory
from carroute.train.trajectory import fit


SENSOR = load_config("configs/real.yaml")["sensor"]


def drive(ep, n=28):
    return [dict(episode_id=ep, ts_us=i*100000, rear_pose_dr=(10., 100.+.15*i, 90.),
                 cones_dr=[[8., 107.], [12., 108.]]) for i in range(n)]


def test_dr_future_labels_no_leakage():
    spec = TrajectorySpec()
    rows = drive(1)
    frames = list(examples(rows, SENSOR, spec))
    assert len(frames) == 5
    current = frames[0]
    assert current.ts_us == 300000
    assert current.bev_history.shape == (4, 1, 96, 96)
    np.testing.assert_allclose(current.future_xy[:, 0], np.arange(1, 21)*.15, atol=1e-6)
    np.testing.assert_allclose(current.future_xy[:, 1], 0, atol=1e-6)
    rows[4].update(rear_pose_dr=(9.9, 100.6, 91.), cones_dr=[])
    changed = next(examples(rows, SENSOR, spec))
    np.testing.assert_array_equal(current.bev_history, changed.bev_history)
    np.testing.assert_array_equal(current.motion, changed.motion)
    np.testing.assert_allclose(changed.future_xy[0], [.15, .1], atol=1e-6)
    np.testing.assert_allclose(changed.future_xy[1:], current.future_xy[1:])


def test_dr_target_interpolation_and_breaks():
    spec = TrajectorySpec(window=2, steps=2)
    rows = drive(1, 4)
    rows[2].update(ts_us=215000, rear_pose_dr=(10., 100.3225, 90.))
    item, = examples(rows, SENSOR, spec)
    np.testing.assert_allclose(item.future_xy[:, 0], [.15, .3], atol=1e-6)
    rows[2]["pose_ts_us"] = 200000
    assert not list(examples(rows, SENSOR, spec))
    assert not list(examples(drive(1, 3) + drive(2, 3), SENSOR, spec))
    assert not list(examples(drive(1, 2) + drive(1, 5)[3:], SENSOR, spec))
    with np.testing.assert_raises(ValueError):
        list(examples(drive(1, 2) + drive(2, 2) + drive(1, 2), SENSOR, spec))
    with np.testing.assert_raises(ValueError):
        list(examples(drive(1, 2) + drive(1, 2), SENSOR, spec))
    with np.testing.assert_raises(ValueError):
        fit(drive(1, 4), drive(1, 4), SENSOR, spec, epochs=1)


def test_dr_trajectory_roundtrip():
    spec = TrajectorySpec()
    torch.set_num_threads(1)
    progress = []
    model, scores = fit(drive(1), drive(2), SENSOR, spec, epochs=1,
                        on_epoch=lambda epoch, loss: progress.append((epoch, loss)))
    assert len(progress) == 1 and progress[0][0] == 1 and np.isfinite(progress[0][1])
    assert scores["validation_windows"] == 5
    assert scores["straight"]["ade_m"] < 1e-5
    assert np.isfinite(scores["network"]["fde_m"])
    stream = spec.stream(SENSOR)
    for i, row in enumerate(drive(2, 4)):
        obs = stream.push_dr(**row, heading_format=spec.heading_format)
        if i < 3:
            assert model.predict(obs) is None
    assert model.predict(obs).shape == (20, 2)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trajectory.npz"
        model.save(path)
        copy = RearTrajectory(SENSOR, spec).restore(path)
        np.testing.assert_allclose(copy.predict(obs), model.predict(obs))
        with np.testing.assert_raises(FileExistsError):
            model.save(path)
        with np.testing.assert_raises(ValueError):
            RearTrajectory(SENSOR, TrajectorySpec(steps=10)).restore(path)
        with np.testing.assert_raises(ValueError):
            RearTrajectory(dict(SENSOR, x_min=-4.), spec).restore(path)
