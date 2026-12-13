"""场景预设与随机布局采样。

- SCENARIO_PRESETS：固定几何参数的预设（标准/窄/宽）。
- LAYOUT_RANGES / sample_layout：随机化布局的采样区间与采样（供随机复现脚本用）。
"""
from copy import deepcopy

SCENARIO_PRESETS = {
    "right_angle_default": {
        "entry_len": 6.0,
        "exit_len": 4.0,
        "turn_radius": 5.0,
        "corridor_half_width": 2.5,
        "cone_spacing": 1.0,
    },
    "tight": {
        "entry_len": 6.0,
        "exit_len": 4.0,
        "turn_radius": 4.0,
        "corridor_half_width": 2.3,
        "cone_spacing": 0.9,
    },
    "wide": {
        "entry_len": 6.0,
        "exit_len": 5.0,
        "turn_radius": 7.0,
        "corridor_half_width": 2.8,
        "cone_spacing": 1.2,
    },
}

# 场景随机化范围（保持与训练分布相近，避免离谱场景导致策略必然失败）
LAYOUT_RANGES = {
    "turn_radius": (5.0, 6.0),          # m，最小转弯半径 wheelbase/tan(0.6)≈3.65m
    "corridor_half_width": (2.4, 2.7),  # m
    "cone_spacing": (0.9, 1.1),         # m
    "entry_noise": (0.02, 0.06),        # 初始位姿/朝向扰动
}


def get_scenario_preset(name, overrides=None):
    """返回场景预设 dict 的深拷贝，可选叠一层 overrides；未知名抛 KeyError。"""
    try:
        preset = deepcopy(SCENARIO_PRESETS[name])
    except KeyError:
        raise KeyError(
            f"未注册场景预设 '{name}'，可用: {sorted(SCENARIO_PRESETS)}"
        ) from None
    if overrides:
        preset.update(overrides)
    return preset


def apply_scenario_preset(config, name):
    """把预设参数合并进 config["scenario"]（就地修改并返回 config）。"""
    config.setdefault("scenario", {})
    config["scenario"].update(get_scenario_preset(name))
    return config


def sample_layout(rng, ranges=None):
    """按 LAYOUT_RANGES 采样一份随机布局（不含方向，方向在 env 里随机）。"""
    ranges = ranges or {}
    unknown = ranges.keys() - LAYOUT_RANGES.keys()
    if unknown:
        raise ValueError(f"Unknown layout parameters: {sorted(unknown)}")
    result = {}
    for key, default in LAYOUT_RANGES.items():
        lo, hi = ranges.get(key, default)
        if not 0 <= lo <= hi or (key != "entry_noise" and lo == 0):
            raise ValueError(f"Invalid range for {key}: {[lo, hi]}")
        result[key] = float(rng.uniform(lo, hi))
    return result


def episode_layout(config, rng, options=None):
    """Explicit replay layouts take precedence over training randomization."""
    scenario = dict(config.get("scenario", {}))
    direction = (options or {}).get("direction", scenario.get("turn_direction", "left"))
    if direction not in ("left", "right", "random"):
        raise ValueError(f"Invalid turn direction: {direction}")
    scenario["turn_direction"] = direction
    if direction == "random":
        scenario["turn_direction"] = rng.choice(["left", "right"])
    layout = (options or {}).get("layout")
    if layout is None:
        layout = sample_layout(rng, scenario.get("layout_ranges")) if scenario.get("randomize_layout") else {}
    for key in ("turn_radius", "corridor_half_width", "cone_spacing"):
        if key in layout:
            scenario[key] = layout[key]
    noise = layout.get("entry_noise", config.get("env", {}).get("entry_noise", 0.0))
    return scenario, noise
