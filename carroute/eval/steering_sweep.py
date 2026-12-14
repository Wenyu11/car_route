"""Reproduce offline 5380 corner boundary tests, independent of the randomized CARLA pairs."""
import argparse
import csv
from itertools import product
from pathlib import Path

import torch

from carroute.common.config import load_config
from carroute.data.trajectory import TrajectorySpec
from carroute.eval.four_wheel import run_four_wheel
from carroute.model.trajectory import RearTrajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=93000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config("configs/four_wheel.yaml")
    net = RearTrajectory(cfg["sensor"], TrajectorySpec()).restore(args.weights)
    sc = cfg["scenario"]
    lengths, halves = sc["inner_length"], sc["half_width"]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", newline="", encoding="utf8") as stream:
        out = csv.writer(stream)
        out.writerow("rate_deg_s warmup_frames prediction_weight inner_m width_m direction seed result gap_m".split())
        for rate, warm, weight in [(30, 3, .15), (30, 0, .15), (20, 3, .15), (45, 3, .15), (30, 3, 0)]:
            for limit in cfg["vehicle"]["steering"].values():
                limit.update(rate_deg_s=rate)
            successes = 0
            for length, half, side in product(lengths, halves, [1, -1]):
                sc.update(history_before_entry=warm, inner_length=[length]*2, half_width=[half]*2,
                          start_jitter=0., prediction_weight=weight)
                ep = run_four_wheel(cfg, net, args.seed, side)
                out.writerow([rate, warm, weight, length, 2*half, ep["direction"],
                              ep["seed"], ep["reason"], ep["min_gap_m"]])
                successes += ep["reason"] == "success"
            print(f"{rate} deg/s, history={warm}, weight={weight}, {successes}/8 passed", flush=True)


if __name__ == "__main__":
    main()
