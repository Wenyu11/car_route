"""One deterministic source for BC tensors, whole-episode review and replay."""
import hashlib
import json
from dataclasses import dataclass

import numpy as np

from carroute.perception.cone_fitting import features
from carroute.planning.square_expert import SquareExpert
from carroute.simulated.registry import build_env

FORMAT = "carroute.square.selection.v1"
VALIDATION_OFFSET = 10000
VALIDATION_COUNT = 64


@dataclass
class Demonstration:
    seed: int
    scenario: dict
    poses: np.ndarray  # pre-action vehicle poses plus terminal pose
    actions: np.ndarray  # exploratory controls, never the BC targets
    clearances: np.ndarray  # post-action
    reason: str
    x: np.ndarray  # clean and jittered inputs, alternating
    y: np.ndarray  # corresponding expert corrections


def demonstrations(env, count, seed, teacher, bc):
    if not 1 <= count <= VALIDATION_OFFSET:
        raise ValueError("Invalid demo count or overlap with validation seeds")
    # One shared RNG is intentional. Filtering *after* generation preserves the
    # original jitter, exploration and sample order for every retained episode.
    rng = np.random.default_rng(seed)
    for i in range(count):
        env.reset(seed=seed + i)
        poses, actions, gaps, inputs, outputs = [], [], [], [], []
        while True:
            poses.append(env.pose.copy())
            for noise in (0., 1.):
                pose = env.pose + noise * rng.normal(0., bc["pose_jitter"])
                inputs.append(features(pose))
                outputs.append([teacher(pose)])
            u = np.clip(teacher(env.pose) + rng.normal(0, bc["exploration"]), -1., 1.)
            _, _, done, timeout, info = env.step([u])
            actions.append(u)
            gaps.append(info["clearance"])
            if done or timeout:
                poses.append(env.pose.copy())
                yield Demonstration(seed + i, env.scenario, np.asarray(poses), np.asarray(actions),
                                    np.asarray(gaps), info["reason"], np.asarray(inputs),
                                    np.asarray(outputs, dtype=np.float32))
                break


def generate(config):
    hp = config["square"]
    return list(demonstrations(build_env(config, "square"), hp["demos"], hp["seed"],
                               SquareExpert(config), hp["bc"]))


def fingerprint(episodes):
    h = hashlib.sha256()
    for ep in episodes:
        meta = [ep.seed, ep.scenario, ep.reason, len(ep.actions)]
        h.update(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
        for array in (ep.x, ep.y, ep.poses, ep.actions, ep.clearances):
            h.update(array.astype("<f4", copy=False).tobytes())
    return h.hexdigest()


def select(episodes, manifest):
    """Verify the exact corpus and episode boundaries before starting training."""
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("Expected a square demonstration selection v1")
    if manifest.get("source") != fingerprint(episodes):
        raise ValueError("Training data changed. Check the profile and rebuild the selection.")
    seeds = manifest.get("seeds")
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds)
            or seeds != sorted(set(seeds))):
        raise ValueError("Expected unique, ordered integer episode seeds")
    wanted = set(seeds)
    kept = [ep for ep in episodes if ep.seed in wanted]
    if len(kept) != len(wanted) or sum(len(ep.x) for ep in kept) != manifest.get("samples"):
        raise ValueError("Unknown training episode or incorrect sample count")
    return kept


def arrays(episodes):
    return (np.concatenate([e.x for e in episodes]), np.concatenate([e.y for e in episodes]),
            sum(e.reason == "success" for e in episodes))
