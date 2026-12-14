"""Synthetic rear-axle DR demonstration with strictly orthogonal cone boundaries."""
import math
import numpy as np

from carroute.common.geometry import to_ego_frame


def dimensions(cfg, seed):
    rng = np.random.default_rng(seed)
    half = rng.uniform(*cfg["half_width"])
    spacing = rng.uniform(*cfg["spacing"])
    entry = (half + rng.uniform(*cfg["inner_length"]) if "inner_length" in cfg
             else cfg["entry_len"])
    return half, spacing, entry


def layout(cfg, seed, sign):
    if sign not in (-1, 1):
        raise ValueError("Use +1 for left, -1 for right")
    half, spacing, entry = dimensions(cfg, seed)
    edges = []
    for offset in (half, -half):
        a = np.array([-entry, offset])
        b = np.array([-offset, offset])
        c = np.array([-offset, cfg["exit_len"]])
        def line(x, y):
            return np.linspace(x, y, 1 + max(1, round(np.linalg.norm(y-x)/spacing)))
        edges.append(np.vstack((line(a, b)[:-1], line(b, c))) * [1., sign])
    return np.vstack(edges)


def detect(cones, pose, rng, cfg):
    local = to_ego_frame(cones, pose[:2], pose[2])
    mask = ((local[:, 0] >= -2.) & (np.linalg.norm(local, axis=1) <= 14.)
            & (rng.random(len(local)) >= cfg["dropout"]))
    seen = rng.permutation(cones[mask])
    return seen + rng.normal(0., cfg["noise_std"], seen.shape)


def reference(cfg, sign, distance, bias=0.):
    """Rounded rear-axle motion only. The two cone rows never use this radius."""
    r = cfg["path_radius"]
    x = -cfg["exit_offset"] - r
    y = -cfg["approach_offset"] + bias
    s = distance - cfg["entry_len"] - x
    angle = np.clip(s / r, 0., math.pi/2)
    return np.array([x + min(s, 0.) + r*math.sin(angle),
                     sign*(y + r*(1.-math.cos(angle)) + max(0., s-r*math.pi/2)),
                     sign*angle])


def synthetic(cfg, episode):
    rng = np.random.default_rng(episode + 1000000)
    sign = 1 if episode % 2 == 0 else -1
    cones = layout(cfg, episode, sign)
    bias = rng.uniform(-.08, .08)
    speed = cfg["speed"] * rng.uniform(.93, 1.07)
    for i in range(500):
        pose = reference(cfg, sign, i*speed*.1, bias)
        seen = detect(cones, pose, rng, cfg)
        yield dict(episode_id=episode, ts_us=i*100000,
                   rear_pose_dr=[*pose[:2], math.degrees(pose[2])], cones_dr=seen.tolist())
        if abs(pose[1]) >= cfg["exit_len"]:
            return
