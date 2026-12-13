"""Balanced, paired CARLA evaluation for the strict-corner steering networks."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from carroute.common.config import load_config
from carroute.common.geometry import to_ego_frame
from carroute.model.square import load_actor, predict
from carroute.simulated.scenarios import sample_layout


def observe(env, rng, noise):
    x, y, yaw = env._ego_pose()
    cones = to_ego_frame(env.cones, [x, y], yaw)
    cones += rng.normal(0., noise, cones.shape)
    split = len(env.scenario["left_edge"])
    return cones[:split], cones[split:]


def run(env, net, cfg, seed, direction, watch=False):
    layout = sample_layout(np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1000000)
    cfg["scenario"]["turn_direction"] = direction
    env.reset(seed=seed, options={"layout": layout})
    assert env._current_direction == direction
    if watch:
        import carla
        spectator = env._world.world.get_spectator()
    period = cfg["square"]["period"]
    trace = []
    while True:
        start = time.monotonic()
        steer = predict(net, *observe(env, rng, cfg["sensor"]["noise_std"]))
        speed = env._speed()
        _, _, done, trunc, info = env.step([steer, env.pi.control(speed)])
        x, y, yaw = env._ego_pose()
        trace.append([x, y, yaw, info["speed"], steer, info["lateral"]])
        if watch:
            t = env._world.vehicle.get_transform()
            location = t.location - t.get_forward_vector() * 4.5 + carla.Location(z=9.5)
            spectator.set_transform(carla.Transform(location, carla.Rotation(pitch=-49, yaw=t.rotation.yaw)))
        if done or trunc:
            break
        time.sleep(max(0., period - (time.monotonic() - start)))
    z = env._world.vehicle.get_location().z
    if abs(z) > 0.5:
        raise RuntimeError(f"Unexpected road height {z}")
    return dict(seed=seed, direction=direction, layout=layout, reason=info["reason"],
                success=bool(info["success"]), steps=len(trace), final_s=round(info["s"], 3),
                max_lateral=round(max(abs(row[5]) for row in trace), 3), z=round(z, 3)), trace


def evaluate(cfg, weights, seed, pairs, out, traces=False, watch=False):
    from carroute.simulated.carla_env import CarRouteEnv
    torch.set_num_threads(1)
    net = load_actor(weights)
    server = cfg["carla"]
    if server.get("use_sync"):
        raise ValueError("Use the asynchronous square.yaml configuration")
    env = CarRouteEnv(cfg, host=server["host"], port=server["port"])
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    rows = []
    out.parent.mkdir(exist_ok=True, parents=True)
    previous_camera = None
    try:
        env._ensure_world()
        world = env._world.world
        if world.get_map().name.split("/")[-1] != "Town04" or world.get_settings().synchronous_mode:
            raise RuntimeError("Start an asynchronous Town04 instance")
        if not cfg["scenario"]["strict_corner"]:
            raise ValueError("Strict corners required")
        if watch:
            previous_camera = world.get_spectator().get_transform()
        for i in range(pairs):
            for direction in ("left", "right"):
                row, trace = run(env, net, cfg, seed + i, direction, watch)
                print(row["seed"], direction, row["reason"], row["final_s"], row["max_lateral"], flush=True)
                if traces:
                    row["trace"] = np.round(trace, 5).tolist()
                rows.append(row)
                report = dict(sha256=digest,
                              carla=env._world.client.get_server_version(), config=cfg["square"],
                              total=len(rows), successes=sum(r["success"] for r in rows), episodes=rows)
                out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    finally:
        env.close()
        if previous_camera is not None:
            world.get_spectator().set_transform(previous_camera)
    for direction in ("left", "right"):
        wins = sum(row["success"] for row in rows if row["direction"] == direction)
        print(f"{direction} {wins}/{pairs}")
    print(f"success {report['successes']}/{len(rows)}")
    return report["successes"] / len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/square.yaml")
    p.add_argument("--weights", type=Path, default=Path("checkpoints/square/ppo.npz"))
    p.add_argument("--seed", type=int, default=70000)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("artifacts/square_eval.json"))
    p.add_argument("--traces", action="store_true")
    p.add_argument("--watch", action="store_true", help="Follow the car with the CARLA spectator")
    p.add_argument("--min-rate", type=float, default=0., help="Exit 1 below this overall rate")
    args = p.parse_args()
    if args.pairs < 1:
        p.error("pairs must be positive")
    if not 0 <= args.min_rate <= 1:
        p.error("min-rate must be between 0 and 1")
    rate = evaluate(load_config(args.config), args.weights, args.seed, args.pairs, args.out, args.traces, args.watch)
    if rate < args.min_rate:
        raise SystemExit(1)
