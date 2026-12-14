"""Square demonstration consistency, episode boundaries and read-only traces."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from carroute.common.config import load_config
from carroute.data.square import arrays, generate, select
from carroute.planning.square_expert import SquareExpert
from carroute.studio.traces import carla_traces, demo_traces
from carroute.studio.workspace import Workspace


def _config():
    cfg = load_config("configs/square.yaml")
    cfg["square"]["demos"] = 8
    return cfg


def test_unfiltered_training_parity():
    episodes = generate(load_config("configs/square.yaml"))
    x, y, wins = arrays(episodes)
    assert len(x) == 23854 and wins == 73
    # Float32 BC inputs and labels captured before introducing the viewer.
    assert hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() == (
        "e14e84c8658fcc7b5aff09bd48b52f703cbcc3e370de781a2a4bc25195a5d870")
    example = json.loads(Path("configs/examples/square_passed.json").read_text(encoding="utf8"))
    chosen = select(episodes, example)
    assert len(chosen) == wins and all(ep.reason == "success" for ep in chosen)
    assert sum(len(ep.x) for ep in chosen) == 16944


def test_demo_alignment():
    cfg = _config()
    teacher = SquareExpert(cfg)
    episodes = generate(cfg)
    for ep, trace in zip(episodes, demo_traces(cfg, episodes)):
        n = len(ep.actions)
        assert len(trace["poses"]) == len(trace["gaps"]) == n + 1
        assert trace["gaps"][0] is None
        assert len(trace["targets"]) == len(trace["actions"]) == n
        assert trace["success"] == (ep.reason == "success")
        assert ep.reason != "collision" or trace["gaps"][-1] <= 0
        assert not np.allclose(trace["targets"], trace["actions"])
        np.testing.assert_allclose(trace["targets"], [teacher(p) for p in ep.poses[:-1]], atol=1e-6)
        np.testing.assert_allclose(ep.x[::2], ep.poses[:-1] / [6, 6, 1], atol=1e-6)


def test_whole_episode_versions_and_label_history():
    cfg = _config()
    with TemporaryDirectory() as directory:
        ws = Workspace(cfg, directory)
        ws.annotate(31415, "keep", "原始标签")
        version = ws.save("测试", [31421, 31415])
        ws.annotate(31415, "exclude", "已复核")
        ws = Workspace(cfg, directory)
        assert ws.labels["31415"]["mark"] == "exclude"
        assert ws.versions() == [version]
        assert version["labels"]["31415"]["note"] == "原始标签"
        assert version["seeds"] == [31415, 31421]
        for seeds in ([], [31415], [31416, 31416], [41415], [70000]):
            with np.testing.assert_raises(ValueError):
                ws.save("invalid", seeds)
        chosen = select(ws.episodes, version)
        assert sum(len(e.x) for e in chosen) == version["samples"]
        x, y, _ = arrays(chosen)
        for tensor, name in ((x, "x"), (y, "y")):
            expected = np.concatenate([getattr(ws.episodes[i], name) for i in (0, 6)])
            np.testing.assert_array_equal(tensor, expected)
        for override in ({"format": "carla"}, {"source": "wrong"}, {"seeds": [True]},
                         {"seeds": [31421, 31415]}, {"seeds": [31415, 31415]},
                         {"seeds": [70000]}, {"samples": 1}):
            with np.testing.assert_raises(ValueError):
                select(ws.episodes, {**version, **override})
        cfg["square"]["bc"]["exploration"] += .01
        with np.testing.assert_raises(ValueError):
            select(generate(cfg), version)


def test_carla_frames_are_post_action_and_centered():
    cfg = _config()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "report.json"
        ep = dict(seed=70000, direction="right", reason="success", success=True,
                  layout={"turn_radius": 5.5}, steps=1)
        report = dict(carla="0.9.15", episodes=[ep], scenario={**cfg["scenario"], "entry_len": 7})
        path.write_text(json.dumps(report), encoding="utf8")
        with np.testing.assert_raises(ValueError):
            carla_traces(cfg, path)
        ep["trace"] = [[12.5, -8, -1.57, 2.9, -.2, -.7]]
        path.write_text(json.dumps(report), encoding="utf8")
        row, = carla_traces(cfg, path)
        assert row["poses"] == [[0, -8, -1.57]]
        assert row["targets"] is None and row["gaps"] is None
        assert row["exit"] < 0 and row["lateral"] == [.7] and row["speed"] == [2.9]
        assert all(abs(abs(x) - row["half"]) < 1e-6 or abs(abs(y) - row["half"]) < 1e-6
                   for x, y in row["cones"])
