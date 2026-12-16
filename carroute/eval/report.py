"""Shared simulation runner for CLI and local Studio jobs."""
from contextlib import closing, nullcontext
from dataclasses import asdict
import hashlib

from carroute.data.trajectory import TrajectorySpec
from carroute.eval.corner import run
from carroute.eval.acceptance import implementation_digest, summarize
from carroute.model.registry import load_model


def load_controller(cfg, weights, *, provider="cpu"):
    from pathlib import Path
    if Path(weights).suffix.lower() == ".onnx":
        from carroute.deploy.runtime import OnnxSteering
        return OnnxSteering(cfg, Path(weights).read_bytes(), provider)
    if provider != "cpu":
        raise ValueError("非 CPU 推理后端仅适用于 ONNX 文件")
    import json
    import numpy as np
    from carroute.model.steering import SteeringCNN
    from carroute.train.ppo import ARCH, TimingPolicy
    with np.load(weights, allow_pickle=False) as data:
        kind = json.loads(str(data["contract"]))["format"]
    if kind==SteeringCNN.architecture:
        return SteeringCNN(cfg,TrajectorySpec()).restore(weights)
    if kind==ARCH:
        return TimingPolicy(cfg,weights)
    return load_model(weights,cfg["sensor"],TrajectorySpec())


def evaluate(cfg, weights, seed, pairs, start, *, host=None, port=2000, town=None, watch=False,
             on_start=None, on_episode=None, provider="cpu"):
    spec = TrajectorySpec()
    model = load_controller(cfg, weights, provider=provider)
    session = nullcontext()
    if host:
        from carroute.simulated.server import Scene
        session = closing(Scene(cfg, host, port, town, watch))
    with session as scene:
        motion = "four_wheel_kinematic" if "steering" in cfg["vehicle"] else "rear_axle_kinematic"
        if cfg["vehicle"].get("front_only"):
            motion = "front_only_kinematic"
        report = dict(site=scene.info if scene else None, motion=motion, start=start,
                      architecture=model.architecture, backend=f"onnxruntime:{provider}" if hasattr(model, "session") else "torch",
                      sensor=cfg["sensor"], sampling=asdict(spec), implementation=implementation_digest(),
                      environment="carla" if host else "offline",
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
    stats = summarize(report)
    report.update(total=stats["total"], passed=stats["passed"], statistics=stats,
                  passed_by_direction={side: stats[side][0] for side in ("left", "right")})
    return report
