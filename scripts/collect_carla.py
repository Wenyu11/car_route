"""CARLA 专家示范采集（薄封装，逻辑在 carroute.data.collect）。"""
import argparse

from carroute.common.config import load_config
from carroute.data.collect import collect_demo
from carroute.simulated.registry import build_env


def collect(config, out_path, episodes):
    env = build_env(config, "carla", seed=0)
    try:
        dataset, successes = collect_demo(env, episodes, source="training")
        dataset.save(out_path)
    finally:
        env.close()
    print(f"saved {dataset.n} transitions -> {out_path}")
    print(f"expert success: {successes}/{episodes}")
    return dataset.n, successes


def main():
    p = argparse.ArgumentParser(description="CARLA 专家示范采集")
    p.add_argument("--config", default="configs/scenario.yaml")
    p.add_argument("--out", default="artifacts/demos_carla.npz")
    p.add_argument("--episodes", type=int, default=20)
    args = p.parse_args()
    collect(load_config(args.config), args.out, args.episodes)


if __name__ == "__main__":
    main()
