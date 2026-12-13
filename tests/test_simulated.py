"""simulated 增强：车型 / 场景预设 / 后端工厂 / 历史 wrapper 测试。"""
import numpy as np

from carroute.common.config import load_config
from carroute.simulated.history import HistoryWrapper
from carroute.simulated.registry import build_env
from carroute.simulated.scenarios import get_scenario_preset, sample_layout
from carroute.simulated.vehicle import get_vehicle


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def test_get_vehicle_fields():
    v = get_vehicle("model3")
    assert v.wheelbase == 2.5
    assert v.max_steer_angle == 0.6
    assert v.carla_blueprint == "vehicle.tesla.model3"


def test_get_vehicle_unknown_raises():
    _assert_raises(KeyError, get_vehicle, "no_such_car")


def test_vehicle_from_config_injects_into_env():
    cfg = load_config("configs/scenario.yaml")
    cfg["vehicle"] = {"type": "audi_a2"}
    env = build_env(cfg, "kinematic", seed=0)
    assert env.wheelbase == 2.6
    assert env.max_steer_angle == 0.65
    env.close()


def test_env_override_wins_over_vehicle():
    cfg = load_config("configs/scenario.yaml")
    cfg["vehicle"] = {"type": "model3"}
    cfg["env"]["wheelbase"] = 3.0
    env = build_env(cfg, "kinematic", seed=0)
    assert env.wheelbase == 3.0
    env.close()


def test_get_scenario_preset_returns_copy():
    p = get_scenario_preset("tight")
    p["turn_radius"] = 999.0
    assert get_scenario_preset("tight")["turn_radius"] == 4.0


def test_scenario_preset_unknown_raises():
    _assert_raises(KeyError, get_scenario_preset, "nope")


def test_sample_layout_within_ranges():
    rng = np.random.default_rng(0)
    lay = sample_layout(rng)
    assert 5.0 <= lay["turn_radius"] <= 6.0
    assert 2.4 <= lay["corridor_half_width"] <= 2.7


def test_build_env_unknown_backend_raises():
    _assert_raises(KeyError, build_env, {}, "no_such_backend")


def test_history_wrapper_injects_history():
    cfg = load_config("configs/scenario.yaml")
    env = HistoryWrapper(build_env(cfg, "kinematic", seed=0), window=5)
    obs, _ = env.reset()
    assert obs["history"].shape == (1, 3)
    obs, *_ = env.step(np.array([0.2, 0.5], dtype=np.float32))
    assert obs["history"].shape == (2, 3)
    env.close()


def test_idle_env_steer_only():
    cfg = load_config("configs/scenario.yaml")
    cfg["scenario"]["turn_direction"] = "left"
    cfg["env"]["idle_speed"] = 1.5
    env = build_env(cfg, "kinematic", seed=0)
    assert env.action_space.shape == (1,)
    obs, _ = env.reset()
    assert obs["state"].shape == (2,)
    a = env.expert_action()
    assert a.shape == (1,)
    obs, _, term, trunc, info = env.step(np.array([0.2], dtype=np.float32))
    assert obs["state"].shape == (2,)
    assert abs(info["speed"] - 1.5) < 1e-6
    env.close()


def test_episode_layout_replay_and_seed():
    cfg = load_config("configs/rl_ha_guarded.yaml")
    env = build_env(cfg)
    obs, _ = env.reset(seed=17)
    path = env.path.copy()
    env.reset(seed=17, options={"layout": {"turn_radius": 7.0, "entry_noise": 0}})
    assert not np.array_equal(path, env.path)
    assert (env._x, env._y, env._yaw) == (0, 0, 0)
    again, _ = env.reset(seed=17)
    assert np.array_equal(path, env.path)
    assert np.array_equal(obs["bev"], again["bev"])
    assert cfg["scenario"]["turn_radius"] == 5.0
