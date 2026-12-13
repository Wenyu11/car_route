"""模型架构注册表与 forward 形状测试。"""
import numpy as np
import torch

from carroute.model.registry import available_models, build_model


def _dummy_config():
    return {
        "model": {"arch": "bev_cnn"},
        "sensor": {"bev_h": 96, "bev_w": 96},
    }


def _obs(n=2, h=96, w=96, state_dim=3):
    return {
        "bev": torch.zeros(n, 1, h, w),
        "state": torch.zeros(n, state_dim),
    }


def test_registry_has_supported_archs():
    assert set(available_models()) == {"bev_cnn", "mlp", "gru", "square"}


def test_bev_cnn_forward_shape():
    policy = build_model("bev_cnn", _dummy_config())
    assert policy(_obs()).shape == (2, 2)


def test_mlp_forward_shape():
    policy = build_model("mlp", _dummy_config())
    assert policy(_obs()).shape == (2, 2)


def test_gru_forward_shape_with_and_without_history():
    policy = build_model("gru", _dummy_config())
    assert policy(_obs()).shape == (2, 2)
    obs = _obs()
    obs["history"] = torch.zeros(2, 10, 3)
    assert policy(obs).shape == (2, 2)


def test_predict_returns_numpy():
    policy = build_model("mlp", _dummy_config())
    a = policy.predict(_obs(n=1))
    assert isinstance(a, np.ndarray)
    assert a.shape == (1, 2)


def test_action_dim_one_forward():
    cfg = _dummy_config()
    cfg["model"]["action_dim"] = 1
    cfg["model"]["state_dim"] = 2
    obs = _obs(state_dim=2)
    for arch in ("bev_cnn", "mlp", "gru"):
        policy = build_model(arch, cfg)
        assert policy(obs).shape == (2, 1)
