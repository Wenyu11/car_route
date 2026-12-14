"""Normalize supported square traces to metres about the strict corner."""
import json

import numpy as np

from carroute.data.square import VALIDATION_COUNT, VALIDATION_OFFSET
from carroute.eval.offline import rollout
from carroute.model.checkpoint import load_actor
from carroute.scenarios.registry import build_scenario
from carroute.simulated.registry import build_env
from carroute.simulated.vehicle import vehicle_from_config


def _rounded(values):
    return np.round(values, 6).tolist()


def _trace(cfg, sc, seed, poses, actions, reason, success, targets=None, gaps=None,
           speed=None, lateral=None):
    if sc.get("type", "square_turn") != "square_turn" or not sc.get("strict_corner"):
        raise ValueError("Expected a strict corner")
    track = build_scenario(sc)
    corner = float(track["reference_path"][-1, 0])
    end = float(track["reference_path"][-1, 1])
    vehicle = vehicle_from_config(cfg)
    if lateral is None:
        x, y = poses[:, 0], poses[:, 1]
        incoming = np.hypot(x - x.clip(-corner, 0), y)
        outgoing = np.hypot(x, y - y.clip(min(0, end), max(0, end)))
        lateral = np.minimum(incoming, outgoing)
    return dict(seed=seed, direction=sc["turn_direction"], success=success, reason=reason,
                vehicle=vehicle.name, length=vehicle.length, width=2 * vehicle.half_width,
                entry=corner, exit=end, half=sc["corridor_half_width"],
                cones=_rounded(track["cones"] - [corner, 0]), poses=_rounded(poses),
                actions=_rounded(actions), lateral=_rounded(np.abs(lateral)),
                targets=_rounded(targets) if targets is not None else None,
                cone_radius=cfg["square"]["dynamics"]["cone_radius"] if gaps is not None else None,
                gaps=[None, *_rounded(gaps)] if gaps is not None else None,
                speed=_rounded(speed) if speed is not None else None)


def demo_traces(cfg, episodes):
    return [_trace(cfg, e.scenario, e.seed, e.poses, e.actions, e.reason, e.reason == "success",
                   targets=e.y[::2, 0].astype(float), gaps=e.clearances) for e in episodes]


def validation(cfg, weights):
    env = build_env(cfg, "square")
    model = load_actor(weights)
    rows = []
    first = cfg["square"]["seed"] + VALIDATION_OFFSET
    for seed in range(first, first + VALIDATION_COUNT):
        poses, actions, gaps = [], [], []

        def record(before, action, info):
            poses.append(before)
            actions.append(action)
            gaps.append(info["clearance"])

        info = rollout(env, model, seed, record)
        poses.append(env.pose.copy())
        rows.append(_trace(cfg, env.scenario, seed, np.asarray(poses), actions,
                           info["reason"], info["success"], gaps=gaps))
    return rows


def carla_traces(cfg, path):
    report = json.loads(path.read_text(encoding="utf8"))
    if not report.get("carla") or not report.get("episodes"):
        raise ValueError("Expected a CARLA eval-square report with --traces")
    rows = []
    for ep in report["episodes"]:
        data = np.asarray(ep.get("trace", []), dtype=float)
        if (data.ndim != 2 or data.shape != (ep["steps"], 6) or not len(data)
                or not np.isfinite(data).all() or ep["direction"] not in ("left", "right")):
            raise ValueError("Expected finite [x,y,yaw,speed,steer,lateral] rows from --traces")
        sc = {**cfg["scenario"], **report.get("scenario", {}), **ep["layout"],
              "turn_direction": ep["direction"]}
        poses = data[:, :3].copy()
        poses[:, 0] -= sc["entry_len"] + sc["turn_radius"]
        vehicle_cfg = dict(cfg, vehicle=report.get("vehicle", cfg["vehicle"]))
        rows.append(_trace(vehicle_cfg, sc, ep["seed"], poses, data[:, 4], ep["reason"],
                           ep["success"], speed=data[:, 3], lateral=data[:, 5]))
    return rows
