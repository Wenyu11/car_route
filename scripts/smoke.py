"""离线冒烟：小规模跑通 collect -> BC -> RL -> eval 全链路（不依赖 CARLA）。

用法: python -m scripts.smoke
"""
import sys

from carroute.common.config import load_config


def main():
    config = load_config("configs/scenario.yaml")
    config["collect"]["episodes"] = 5
    config["collect"]["out"] = "artifacts/smoke_demos.npz"
    config["bc"]["epochs"] = 5
    config["bc"]["batch_size"] = 64
    config["bc"]["demos_path"] = config["collect"]["out"]
    config["bc"]["checkpoint"] = "artifacts/smoke_bc.pt"
    config["rl"]["total_timesteps"] = 2048
    config["rl"]["n_envs"] = 2
    config["rl"]["n_steps"] = 256
    config["rl"]["batch_size"] = 64
    config["rl"]["bc_init"] = config["bc"]["checkpoint"]
    config["rl"]["checkpoint"] = "artifacts/smoke_rl"
    config["eval"]["episodes"] = 5
    config["eval"]["use_rl"] = True
    config["eval"]["bc_path"] = config["bc"]["checkpoint"]
    config["eval"]["rl_path"] = config["rl"]["checkpoint"] + ".zip"

    from carroute.simulated.collect_demo import collect
    from carroute.train.bc import train as train_bc
    from carroute.eval.runner import evaluate, load_policy
    from carroute.train.rl import train as train_rl

    print("== 1) 采集示范 ==")
    collect(config, config["collect"]["out"], config["collect"]["episodes"])

    print("== 2) BC 训练 ==")
    train_bc(config, config["bc"]["demos_path"], config["bc"]["checkpoint"])

    print("== 3) RL 训练（BC 热启动）==")
    train_rl(config, config["rl"]["bc_init"], config["rl"]["checkpoint"])

    print("== 4) 评估 ==")
    policy, kind = load_policy(config, config["eval"]["bc_path"], config["eval"]["rl_path"])
    succ, reasons, avg_r = evaluate(config, policy, kind, config["eval"]["episodes"])
    print(f"success {succ}/{config['eval']['episodes']}, avg_reward {avg_r:.2f}, reasons {reasons}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
