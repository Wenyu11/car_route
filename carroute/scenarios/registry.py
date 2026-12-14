"""Static scenario selection shared by simulation, inspection, feedback and evaluation."""
import numpy as np

from carroute.eval.four_wheel import run_four_wheel
from carroute.scenarios.contracts import Scenario, check_episode, check_frames
from carroute.scenarios.corner import detect
from carroute.scenarios.four_wheel import demonstration


class StrictCorner:
    kind = "strict_corner_v1"
    title = "严格直角弯 · 14 m 感知"
    observe = staticmethod(detect)

    def expert(self, cfg, seed, *, replay_side=None):
        return demonstration(cfg, seed, replay_side=replay_side, observe=self.observe)

    def rollout(self, cfg, net, seed, sign, scene):
        return run_four_wheel(cfg, net, seed, sign, scene, observe=self.observe)


class ShortRangeCorner(StrictCorner):
    """Example scenario with a shorter observation range and unchanged physical cones."""
    kind = "short_range_corner_v1"
    title = "严格直角弯 · 9 m 短视距"

    @staticmethod
    def observe(cones, pose, rng, sc):
        seen = detect(cones, pose, rng, sc)
        return seen[np.linalg.norm(seen - pose[:2], axis=1) <= 9.]


DEFAULT_SCENARIO = StrictCorner.kind
SCENARIOS: dict[str, Scenario] = {}
for scenario in (StrictCorner(), ShortRangeCorner()):
    if not scenario.kind or scenario.kind in SCENARIOS or not scenario.title:
        raise ValueError(f"Invalid or duplicate scenario {scenario.kind}")
    SCENARIOS[scenario.kind] = scenario


def resolve(cfg) -> Scenario:
    kind = cfg["scenario"].get("kind", DEFAULT_SCENARIO)
    if not isinstance(kind, str) or kind not in SCENARIOS:
        raise ValueError("未知仿真场景，请检查代码版本与场景注册表")
    return SCENARIOS[kind]


def expert_frames(cfg, seed, *, replay_side=None):
    if replay_side not in (None, 1, -1):
        raise ValueError("Expected signed replay direction")
    frames = list(resolve(cfg).expert(cfg, seed, replay_side=replay_side))
    check_frames(frames, seed)
    return frames


def rollout(cfg, net, seed, sign, scene=None):
    if sign not in (1, -1):
        raise ValueError("Expected signed turn direction")
    episode = resolve(cfg).rollout(cfg, net, seed, sign, scene)
    return check_episode(episode, seed, sign)
