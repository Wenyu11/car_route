"""YAML 配置加载 + 全量默认配置。"""
import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "scenario": {
        "entry_len": 6.0,
        "exit_len": 4.0,
        "strict_corner": True,
        "turn_radius": 5.0,  # Straight extension on each arm in strict mode.
        "turn_direction": "left",  # left / right / random
        "corridor_half_width": 2.5,  # CARLA 实车车身(4.7m)转弯时前角外摆 ~1.4m，1.75 会碰外侧锥桶，加宽到 2.5
        "cone_spacing": 1.0,
        "ds": 0.05,
    },
    "env": {
        "dt": 0.1,
        "v_max": 5.0,
        "v_target": 3.0,
        "idle_speed": None,  # None=油门模式；float=怠速转向-only（固定车速，仅输出转向角）
        "max_steps": 300,
        "cone_radius": 0.3,
        "entry_noise": 0.05,  # 起始位姿扰动 (m / rad)
    },
    "vehicle": {
        "type": "model3",  # 车型注册键，见 carroute/simulated/vehicle.py
    },
    "sensor": {
        "bev_h": 96,
        "bev_w": 96,
        "x_min": -6.0,
        "x_max": 16.0,
        "y_min": -16.0,
        "y_max": 16.0,
        "noise_std": 0.05,
        "dropout": 0.0,
        "max_range": 20.0,
        "fov_deg": 360.0,
    },
    "model": {
        "arch": "bev_cnn",  # bev_cnn / mlp / gru
        "state_dim": 3,
        "action_dim": 2,  # 2=[steer,throttle]；1=[steer]（实车转向-only）
        "bev_out": 128,
        "state_out": 32,
        "hidden": 128,
        # mlp
        "mlp_downsample": 24,
        "mlp_hidden": 256,
        # gru
        "gru_hidden": 128,
        "gru_layers": 1,
    },
    "reward": {
        "k_progress": 1.0,
        "k_lateral": 1.0,
        "k_heading": 0.5,
        "k_speed": 0.1,
        "k_smooth": 0.1,
        "k_collision": 10.0,
        "k_step": 0.01,
        "success_bonus": 50.0,
        "goal_margin": 1.0,
        "max_lateral": 3.0,
    },
    "expert": {
        "lookahead": 1.5,
        "target_speed": 3.0,
        "kp": 1.0,
        "ki": 0.1,
    },
    "collect": {
        "episodes": 20,
        "out": "artifacts/demos.npz",
    },
    "bc": {
        "epochs": 50,
        "batch_size": 128,
        "lr": 1e-3,
        "val_split": 0.1,
        "demos_path": "artifacts/demos.npz",
        "checkpoint": "artifacts/bc.pt",
    },
    "rl": {
        "total_timesteps": 200000,
        "n_envs": 4,
        "lr": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "ent_coef": 0.0,
        "seed": 0,
        "bc_init": "artifacts/bc.pt",
        "checkpoint": "artifacts/rl",
    },
    "dagger": {
        "n_rounds": 3,
        "beta_0": 0.5,
        "decay": 0.7,
        "epochs": 10,
        "rollouts_per_round": 5,
    },
    "eval": {
        "episodes": 50,
        "bc_path": "artifacts/bc.pt",
        "rl_path": "artifacts/rl.zip",
        "use_rl": True,
    },
    "carla": {
        # 场景坐标系原点映射到 CARLA 世界的位置（Town04 原点 (0,0) 是建筑，需偏移）。
        # 注意：spawn_origin 是「规划器坐标」（x 东、y 北），经 carla_backend 换算到 CARLA。
        # Town04 junction 916, approach heading north.
        "spawn_origin": {"x": 202.0, "y": 237.0, "yaw": 90.0},
        "host": "127.0.0.1",
        "port": 2000,
        "town": "Town04",
        # 0.9.15 cp39 客户端 apply_settings(同步模式) 会触发世界重载（actors 归零、
        # 偶发永久卡 0），不可靠。保持 False = 纯异步模式（不调用 apply_settings）。
        "use_sync": False,
    },
    "data": {
        "root": "data",
        "sources": ["training", "dagger", "real"],
        "processed_name": "combined_train.npz",
    },
}


def deep_merge(base, override):
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def _read_profile(path, parents=()):
    path = path.resolve()
    if path in parents:
        raise ValueError(f"Config include cycle: {path}")
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    includes = cfg.pop("include", [])
    if not isinstance(includes, list):
        raise ValueError(f"Expected a list of relative includes: {path}")
    merged = {}
    for include in includes:
        deep_merge(merged, _read_profile(path.parent / include, parents + (path,)))
    return deep_merge(merged, cfg)


def load_config(path):
    """Defaults < includes in declared order < local keys. Never modify DEFAULTS."""
    return deep_merge(copy.deepcopy(DEFAULTS), _read_profile(Path(path)))
