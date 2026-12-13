"""评估模块：指标与 runner 测试。"""
import numpy as np

from carroute.common.config import load_config
from carroute.eval.metrics import closed_loop_metrics, regression_metrics
from carroute.eval.runner import act, build_eval_env, evaluate, run_episode
from carroute.model.registry import build_model


def test_regression_metrics_exact():
    y = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    p = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    m = regression_metrics(y, p)
    assert m["joint"]["mse"] == 0.0
    assert m["joint"]["r2"] == 1.0
    assert m["per_dim"]["steer"]["mse"] == 0.0


def test_regression_metrics_constant_label_nan_r2():
    y = np.array([[0.5, 0.0], [0.5, 0.0]], dtype=np.float64)
    p = np.array([[0.4, 0.1], [0.6, -0.1]], dtype=np.float64)
    m = regression_metrics(y, p)
    assert np.isnan(m["per_dim"]["steer"]["r2"])


def test_closed_loop_metrics():
    eps = [
        {"success": True, "reason": "success", "reward": 50.0, "steps": 100, "max_lateral": 0.2},
        {"success": False, "reason": "collision", "reward": -10.0, "steps": 50, "max_lateral": 1.5},
    ]
    m = closed_loop_metrics(eps)
    assert m["episodes"] == 2
    assert m["success"] == 1
    assert abs(m["success_rate"] - 0.5) < 1e-9
    assert m["reasons"] == {"success": 1, "collision": 1}


def test_build_eval_env_kinematic():
    cfg = load_config("configs/scenario.yaml")
    env = build_eval_env(cfg, "kinematic", seed=0)
    obs, _ = env.reset()
    assert set(obs.keys()) == {"bev", "state"}


def test_act_and_run_episode_kinematic():
    cfg = load_config("configs/scenario.yaml")
    policy = build_model("mlp", cfg)
    obs = {"bev": np.zeros((1, 96, 96), dtype=np.float32),
           "state": np.zeros(3, dtype=np.float32)}
    a = act(policy, "bc", obs)
    assert a.shape == (2,)
    rec = run_episode(cfg, policy, "bc", "left", seed=0, backend="kinematic")
    for k in ("success", "reason", "reward", "steps"):
        assert k in rec


def test_evaluate_returns_tuple():
    cfg = load_config("configs/scenario.yaml")
    policy = build_model("mlp", cfg)
    succ, reasons, avg_r = evaluate(cfg, policy, "bc", 2, direction="left", backend="kinematic")
    assert isinstance(succ, int)
    assert isinstance(reasons, dict)
    assert isinstance(avg_r, float)


def test_mirror_action_preserves_observation_and_cancels_bias():
    from carroute.eval.runner import symmetric_action

    class Biased:
        def predict(self, obs):
            steer = obs["state"][1] + obs["bev"][0, 0, 0] + 0.1
            return np.array([[steer, 0.5]])

    obs = {"bev": np.array([[[0.4, 0.0]]]), "state": np.array([0.3, 0.2, 0.1])}
    assert np.allclose(symmetric_action(Biased(), "bc", obs), [0.4, 0.5])
    assert np.allclose(obs["state"], [0.3, 0.2, 0.1])
    assert np.allclose(obs["bev"], [[[0.4, 0.0]]])
