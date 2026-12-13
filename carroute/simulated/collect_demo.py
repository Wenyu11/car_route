"""BC 示范采集（离线 kinematic 薄封装）。

采集逻辑已迁到 carroute/data/collect.py；此处保留 collect(config, out_path, episodes)
以兼容 scripts/smoke.py、scripts/train_bc.py 等旧调用方。
"""
import argparse

from carroute.common.config import load_config
from carroute.data.collect import collect_demo
from carroute.simulated.registry import build_env


def collect(config, out_path, episodes):
    env = build_env(config, "kinematic", seed=0)
    try:
        dataset, successes = collect_demo(env, episodes, source="training")
        dataset.save(out_path)
    finally:
        env.close()
    print(f"saved {dataset.n} transitions -> {out_path}")
    print(f"expert success: {successes}/{episodes}")
    return dataset.n, successes


def main():
    p = argparse.ArgumentParser(description="采集 BC 示范（离线 kinematic）")
    p.add_argument("--config", default="configs/scenario.yaml")
    p.add_argument("--out", default=None)
    p.add_argument("--episodes", type=int, default=None)
    args = p.parse_args()
    config = load_config(args.config)
    out = args.out or config["collect"].get("out", "artifacts/demos.npz")
    episodes = args.episodes or config["collect"].get("episodes", 20)
    collect(config, out, episodes)


if __name__ == "__main__":
    main()
