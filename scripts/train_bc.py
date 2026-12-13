"""离线「BC 基线」完整流程：采集示范 → 行为克隆 → 评估（不依赖 CARLA）。

用法: python -m scripts.train_bc
产物: artifacts/demos.npz, artifacts/bc.pt
"""
import sys

from carroute.simulated.collect_demo import collect
from carroute.train.bc import train as train_bc
from carroute.eval.runner import evaluate, load_policy
from carroute.common.config import load_config


def main():
    config = load_config("configs/scenario.yaml")
    collect_episodes = config["collect"].get("episodes", 40)
    demos = config["collect"].get("out", "artifacts/demos.npz")
    bc_ckpt = config["bc"].get("checkpoint", "artifacts/bc.pt")
    bc_epochs = config["bc"].get("epochs", 50)

    print(f"== 1) 采集示范 ({collect_episodes} 集) ==")
    collect(config, demos, collect_episodes)

    print(f"== 2) BC 训练 ({bc_epochs} epochs) ==")
    train_bc(config, demos, bc_ckpt)

    print("== 3) BC 评估 ==")
    policy, kind = load_policy(config, bc_ckpt, None)
    succ, reasons, avg_r = evaluate(config, policy, kind, config["eval"].get("episodes", 50))
    print(f"BC success {succ}/{config['eval'].get('episodes', 50)}, avg_reward {avg_r:.2f}, reasons {reasons}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
