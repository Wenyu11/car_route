"""Balanced, paired CARLA evaluation for the strict-corner steering networks."""
import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from carroute.common.config import load_config
from carroute.model.checkpoint import digest, load_actor
from carroute.model.square import predict
from carroute.simulated.registry import build_env
from carroute.scenarios.layouts import sample_layout


def run(env, net, cfg, seed, direction, watch=False):
    layout = sample_layout(np.random.default_rng(seed), cfg["scenario"].get("layout_ranges"))
    rng = np.random.default_rng(seed + 1000000)
    env.reset(seed=seed, options={"layout": layout, "direction": direction})
    if env.direction != direction:
        raise RuntimeError("Unexpected turn direction")
    period = cfg["square"]["period"]
    trace = []
    while True:
        start = time.monotonic()
        steer = predict(net, *env.cone_rows(rng, cfg["sensor"]["noise_std"]))
        _, _, done, trunc, info = env.step(env.with_speed_control(steer))
        x, y, yaw = env.ego_pose()
        trace.append([x, y, yaw, info["speed"], steer, info["lateral"]])
        if watch:
            env.follow_vehicle()
        if done or trunc:
            break
        time.sleep(max(0., period - (time.monotonic() - start)))
    z = env.road_height
    if abs(z) > 0.5:
        raise RuntimeError(f"Unexpected road height {z}")
    return dict(seed=seed, direction=direction, layout=layout, reason=info["reason"],
                success=bool(info["success"]), steps=len(trace), final_s=round(info["s"], 3),
                max_lateral=round(max(abs(row[5]) for row in trace), 3), z=round(z, 3)), trace


def evaluate(cfg, weights, seed, pairs, out, traces=False, watch=False):
    if pairs < 1:
        raise ValueError("Expected at least one pair")
    if cfg["carla"].get("use_sync"):
        raise ValueError("Use an asynchronous CARLA instance")
    scenario = cfg["scenario"]
    if not scenario["strict_corner"] or scenario.get("type", "square_turn") != "square_turn":
        raise ValueError("Square policies require strict right angles")
    torch.set_num_threads(1)
    net = load_actor(weights)
    checksum = digest(weights)
    rows = []
    out.parent.mkdir(exist_ok=True, parents=True)
    with closing(build_env(cfg, "carla")) as env, env.evaluation_session(watch) as version:
        for i in range(pairs):
            for direction in ("left", "right"):
                row, trace = run(env, net, cfg, seed + i, direction, watch)
                print(row["seed"], direction, row["reason"], row["final_s"], row["max_lateral"], flush=True)
                if traces:
                    row["trace"] = np.round(trace, 5).tolist()
                rows.append(row)
                report = dict(sha256=checksum,
                              carla=version, config=cfg["square"],
                              scenario=cfg["scenario"], vehicle=cfg["vehicle"],
                              total=len(rows), successes=sum(r["success"] for r in rows), episodes=rows)
                out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for direction in ("left", "right"):
        wins = sum(row["success"] for row in rows if row["direction"] == direction)
        print(f"{direction} {wins}/{pairs}")
    print(f"success {report['successes']}/{len(rows)}")
    return report["successes"] / len(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/square.yaml")
    p.add_argument("--weights", type=Path, default=Path("checkpoints/square/ppo.npz"))
    p.add_argument("--seed", type=int, default=70000)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("artifacts/square_eval.json"))
    p.add_argument("--traces", action="store_true")
    p.add_argument("--watch", action="store_true", help="Follow the car with the CARLA spectator")
    p.add_argument("--min-rate", type=float, default=0., help="Exit 1 below this overall rate")
    args = p.parse_args(argv)
    if args.pairs < 1:
        p.error("pairs must be positive")
    if not 0 <= args.min_rate <= 1:
        p.error("min-rate must be between 0 and 1")
    rate = evaluate(load_config(args.config), args.weights, args.seed, args.pairs, args.out, args.traces, args.watch)
    if rate < args.min_rate:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
