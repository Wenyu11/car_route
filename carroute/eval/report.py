"""生成结构化评估报告 JSON（左/右转各 N 集 + 轨迹记录）。"""
import argparse
import json
import os

from carroute.common.config import load_config
from carroute.eval.metrics import closed_loop_metrics
from carroute.eval.runner import load_policy, run_episode

# (名称, 路径, 类型) —— 不存在的模型自动跳过
MODELS = [
    ("bc_carla", "artifacts/bc_carla.pt", "bc"),
    ("rl_50k", "artifacts/rl_carla.zip", "rl"),
    ("rl_200k", "artifacts/rl_carla_gpu.zip", "rl"),
]
TRAJ_MODEL = "artifacts/rl_carla_gpu.zip"


def generate_report(config, episodes, out, models=MODELS, traj_model=TRAJ_MODEL, backend="kinematic"):
    report = {"meta": {"episodes_per_direction": episodes, "env": backend}}
    traj = {}
    for name, path, kind in models:
        if not os.path.exists(path):
            print(f"skip {name}: {path} 不存在")
            continue
        print(f"评估 {name} ({path}) ...")
        bc = path if kind == "bc" else None
        rl = path if kind == "rl" else None
        policy, _ = load_policy(config, bc, rl)
        entry = {"path": path}
        for d in ("left", "right"):
            recs = [run_episode(config, policy, kind, d, seed=2000 + i, backend=backend)
                    for i in range(episodes)]
            entry[d] = closed_loop_metrics(recs)
        entry["overall"] = {
            "episodes": 2 * episodes,
            "success": entry["left"]["success"] + entry["right"]["success"],
            "success_rate": (entry["left"]["success"] + entry["right"]["success"])
            / (2 * episodes),
        }
        report[name] = entry
        if path == traj_model:
            for d in ("left", "right"):
                rec = run_episode(config, policy, kind, d, seed=7, backend=backend, record=True)
                traj[d] = rec
                print(f"  轨迹 {d}: success={rec['success']} steps={rec['steps']}")
    report["traj"] = traj

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print("\n=== 汇总 ===")
    for name, _, _ in models:
        if name in report:
            r = report[name]
            print(f"{name:9s} 总体 {r['overall']['success']}/{r['overall']['episodes']} "
                  f"({100 * r['overall']['success_rate']:.1f}%)   "
                  f"左 {r['left']['success']}/{r['left']['episodes']}   "
                  f"右 {r['right']['success']}/{r['right']['episodes']}")
    print(f"report -> {out}")
    return report


def record_trajectories(config, rl_path, out, backend="carla"):
    """记录 RL 策略的左/右转轨迹到 JSON（默认 CARLA）。"""
    policy, kind = load_policy(config, None, rl_path)
    data = {}
    for d in ("left", "right"):
        print(f"记录 {backend} {d} 转轨迹 ...")
        data[d] = run_episode(config, policy, kind, d, seed=7, backend=backend, record=True)
        r = data[d]
        print(f"  success={r['success']} steps={r['steps']} reason={r['reason']}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"saved -> {out}")
    return data


def run_cli(argv, default_backend="kinematic"):
    p = argparse.ArgumentParser(description="生成评估报告")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--backend", default=default_backend, choices=["kinematic", "carla"])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out", default="artifacts/eval_report.json")
    args = p.parse_args(argv)
    config = load_config(args.config)
    generate_report(config, args.episodes, args.out, backend=args.backend)


def run_cli_traj(argv):
    p = argparse.ArgumentParser(description="记录 CARLA 策略轨迹")
    p.add_argument("--rl", default="artifacts/rl_carla_gpu.zip")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--out", default="artifacts/carla_traj.json")
    args = p.parse_args(argv)
    config = load_config(args.config)
    record_trajectories(config, args.rl, args.out, backend="carla")


def main():
    import sys

    run_cli(sys.argv[1:], "kinematic")


if __name__ == "__main__":
    main()
