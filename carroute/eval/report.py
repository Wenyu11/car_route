"""Shared simulation runner for CLI and local Studio jobs."""
from contextlib import closing, nullcontext
import hashlib

from carroute.data.trajectory import TrajectorySpec
from carroute.eval.corner import run
from carroute.model.trajectory import RearTrajectory


def evaluate(cfg, weights, seed, pairs, start, *, host=None, port=2000, town=None, watch=False,
             on_start=None, on_episode=None):
    model = RearTrajectory(cfg["sensor"], TrajectorySpec()).restore(weights)
    session = nullcontext()
    if host:
        from carroute.simulated.server import Scene
        session = closing(Scene(cfg, host, port, town, watch))
    with session as scene:
        motion = "four_wheel_kinematic" if "steering" in cfg["vehicle"] else "rear_axle_kinematic"
        report = dict(site=scene.info if scene else None, motion=motion, start=start,
                      sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                      vehicle=cfg["vehicle"], scenario=cfg["scenario"], episodes=[])
        if on_start:
            on_start(report["site"])
        for current in range(seed, seed+pairs):
            for sign in (1, -1):
                ep = run(cfg, model, current, sign, scene, start)
                report["episodes"].append(ep)
                if on_episode:
                    on_episode(ep)
    report["total"] = len(report["episodes"])
    report["passed"] = sum(e["reason"] == "success" for e in report["episodes"])
    report["passed_by_direction"] = {
        side: sum(e["reason"] == "success" and e["direction"] == side for e in report["episodes"])
        for side in ("left", "right")}
    return report
