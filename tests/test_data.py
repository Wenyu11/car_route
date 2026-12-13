"""data 模块：schema / dataset / store / collect / ingest 测试。"""
import os
import shutil
import tempfile

import numpy as np

from carroute.data.collect import collect_demo
from carroute.data.dataset import TransitionDataset
from carroute.data.ingest_real import ingest_real
from carroute.data.store import DataStore
from carroute.simulated.registry import build_env


def _make_dataset(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return TransitionDataset(
        {
            "bev": rng.random((n, 1, 96, 96)).astype(np.float32),
            "state": rng.random((n, 3)).astype(np.float32),
            "action": rng.random((n, 2)).astype(np.float32),
            "episode_id": np.arange(n, dtype=np.int32),
        },
        {"source": "training"},
    )


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def test_dataset_roundtrip():
    tmp = tempfile.mkdtemp()
    try:
        d = _make_dataset()
        path = os.path.join(tmp, "x.npz")
        d.save(path)
        d2 = TransitionDataset.load(path)
        assert d2.n == 8
        assert np.allclose(d2.arrays["bev"], d.arrays["bev"])
        assert d2.meta["source"] == "training"
        assert os.path.exists(path[:-4] + ".meta.json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_dataset_merge_optional_alignment():
    a = _make_dataset(4, seed=0)
    b = _make_dataset(5, seed=1)
    m = TransitionDataset.merge([a, b])
    assert m.n == 9
    assert "episode_id" in m.arrays
    c = TransitionDataset({k: v for k, v in b.arrays.items() if k != "episode_id"}, b.meta)
    m2 = TransitionDataset.merge([a, c])
    assert m2.n == 9
    assert "episode_id" not in m2.arrays


def test_train_val_split():
    d = _make_dataset(10)
    tr, va = d.train_val_split(val_frac=0.3, seed=0)
    assert va.n == 3
    assert tr.n == 7


def test_load_missing_required_raises():
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "bad.npz")
        np.savez_compressed(path, state=np.zeros((2, 3), dtype=np.float32))
        _assert_raises(KeyError, TransitionDataset.load, path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_store_add_manifest_and_processed():
    tmp = tempfile.mkdtemp()
    try:
        store = DataStore(tmp)
        p = store.add(_make_dataset(4), "training")
        assert p.startswith(os.path.join(tmp, "raw", "training"))
        assert store.list_raw("training") == [p]
        assert os.path.exists(os.path.join(tmp, "manifest.json"))
        out = store.build_processed()
        assert out is not None
        assert TransitionDataset.load(out).n == 4
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_store_unknown_source_raises():
    tmp = tempfile.mkdtemp()
    try:
        store = DataStore(tmp)
        _assert_raises(KeyError, store.add, _make_dataset(2), "nope")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_collect_demo_kinematic():
    from carroute.common.config import load_config

    cfg = load_config("configs/scenario.yaml")
    cfg["scenario"]["turn_direction"] = "left"
    env = build_env(cfg, "kinematic", seed=0)
    try:
        ds, succ = collect_demo(env, 3, source="training", seed=0, verbose=False)
        assert ds.n > 0
        assert ds.arrays["bev"].shape[1:] == (1, 96, 96)
        assert ds.arrays["state"].shape == (ds.n, 3)
        assert ds.arrays["action"].shape == (ds.n, 2)
        assert ds.meta["source"] == "training"
        assert 0 <= succ <= 3
    finally:
        env.close()


def test_ingest_real_steering_only():
    rows = [
        {"cones": [[3.0, -0.5, 0.0], [8.0, 0.5, 0.1]], "steer": 0.3, "episode_id": 0},
        {"cones": [[3.2, -0.6, 0.0], [8.5, 0.6, 0.1]], "steer": 0.6, "episode_id": 0},
        {"cones": [[3.0, -0.5, 0.0]], "steer": -0.6, "episode_id": 1},
    ]
    ds = ingest_real(rows, steer_scale=0.6, v_idle=1.5, v_max=5.0)
    assert ds.n == 3
    assert ds.arrays["bev"].shape == (3, 1, 96, 96)
    assert ds.arrays["bev"].sum() > 0
    assert ds.arrays["state"].shape == (3, 2)
    assert ds.arrays["action"].shape == (3, 1)
    assert ds.meta["source"] == "real"
    assert ds.meta["action_dim"] == 1
    np.testing.assert_allclose(ds.arrays["action"][:, 0], [0.5, 1.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(ds.arrays["state"][:, 0], [0.3, 0.3, 0.3], atol=1e-6)
    np.testing.assert_allclose(ds.arrays["state"][:, 1], [0.0, 0.5, 0.0], atol=1e-6)
