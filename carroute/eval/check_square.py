"""Check released weights without CARLA, or evaluate a newly trained pair."""
import argparse
from pathlib import Path

import torch

from carroute.common.config import load_config
from carroute.model.checkpoint import digest, load_actor
from carroute.simulated.square import SquareEnv
from carroute.eval.offline import score


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/square.yaml")
    p.add_argument("--directory", type=Path, default=Path("checkpoints/square"))
    p.add_argument("--episodes", type=int, default=64)
    args = p.parse_args(argv)
    if args.episodes < 1:
        p.error("episodes must be positive")
    torch.set_num_threads(1)
    config = load_config(args.config)
    env = SquareEnv(config)
    for name in ["bc", "ppo"]:
        path = args.directory / (name + ".npz")
        net = load_actor(path)
        wins = score(env, net, config["square"]["seed"] + 10000, args.episodes)
        print(f"{name} {wins}/{args.episodes} sha256={digest(path)}")


if __name__ == "__main__":
    main()
