"""Only synthetic inputs."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from carroute.common.config import load_config
from carroute.data.drives import load_drives, split_rows, fingerprint
from carroute.scenarios.corner import layout, synthetic
from carroute.simulated.vehicle import Vehicle


def test_geometry_and_sweep():
    car = Vehicle(**load_config()["vehicle"])
    assert len(car.wheels()) == 4
    assert np.isclose(car.wheels()[0, 0], car.wheelbase)
    obstacles = np.array([[6., 0.]])
    pose, gap, wheel = car.step((0., 0., 0.), 0., 10., obstacles, .3)
    assert gap <= 0 and pose[0] < 2 and wheel > gap
    pose, _, _ = car.step((0., 0., 0.), 1., .1, obstacles, .3)
    assert np.isclose(pose[2], .1*car.max_curvature)
    with np.testing.assert_raises(ValueError):
        Vehicle(**dict(load_config()["vehicle"], rear_overhang=10.))


def test_exact_corner_and_mirror():
    cfg = load_config()["scenario"]
    left = layout(cfg, 11, 1)
    np.testing.assert_allclose(left*[1., -1.], layout(cfg, 11, -1))
    delta = np.diff(left, axis=0)
    # One jump from the end of row 1 to the start of row 2.
    assert sum((delta[:, 0] != 0) & (delta[:, 1] != 0)) == 1
    for edge in np.split(left, np.flatnonzero(delta[:, 0] < 0)+1):
        assert np.count_nonzero(np.diff(edge[:, 0]) > 0) > 2
        assert np.count_nonzero(np.diff(edge[:, 1]) > 0) > 2


def test_ids_labels_and_splits():
    cfg = load_config()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "example.jsonl"
        rows = list(synthetic(cfg["scenario"], 1000))
        path.write_text("\n".join(json.dumps(row) for row in rows))
        drives = load_drives(cfg, [path], 1)
        a, b = split_rows(drives, ["real/1000"], ["sim/1000"])
        assert next(a)["episode_id"] != next(b)["episode_id"]
        with np.testing.assert_raises(ValueError):
            split_rows(drives, ["real/1000"], ["real/1000"])
        with np.testing.assert_raises(ValueError):
            load_drives(cfg, [path, path], 0)
        before = fingerprint(drives)
        drives["real/1000"].pop()
        assert before != fingerprint(drives)

def test_alignment_uses_only_scans():
    from carroute.eval.corner import approach
    cfg = load_config()
    car = Vehicle(**cfg['vehicle'])
    sc = cfg["scenario"]
    assert approach([np.empty((0, 2))], sc, car) is None
    for sign in (1, -1):
        points = layout(sc, 2, sign) + [sc["entry_len"], 0.]
        arc, inferred = approach([points[::-1]], sc, car)
        assert sign == inferred
        pose = [0., 0., 0.]
        for k in arc:
            pose, gap, _ = car.step(pose, k, .15, points, sc["cone_radius"])
            assert gap > 0.
        assert abs(pose[1]+sign*sc['alignment_offset']) < .001
        assert abs(pose[2]) < 1e-6


def test_synthetic_release():
    from carroute.eval.corner import run
    from carroute.data.trajectory import TrajectorySpec
    from carroute.model.trajectory import RearTrajectory
    import torch
    torch.set_num_threads(1)
    cfg = load_config()
    net = RearTrajectory(cfg["sensor"], TrajectorySpec()).restore("checkpoints/dr/trajectory.npz")
    for sign in (-1, 1):
        out = run(cfg, net, 80001, sign, start="align")
        assert out["reason"] == "success", out["reason"]
        assert out["min_gap_m"] > 0
