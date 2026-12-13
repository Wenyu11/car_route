"""统一评估 runner：同一份代码服务 kinematic 与 carla 后端。"""
import argparse

import numpy as np
import torch
from stable_baselines3 import PPO

from carroute.common.config import load_config
from carroute.model.registry import build_model


def build_eval_env(config, backend, seed=None):
    if backend == "carla":
        from carroute.simulated.carla_env import CarRouteEnv

        return CarRouteEnv(config, seed=seed)
    from carroute.simulated.kinematic_env import KinematicEnv

    return KinematicEnv(config, seed=seed)


def load_policy(config, bc_path, rl_path):
    """返回 (policy, kind)。rl_path 优先；否则加载 BC 权重。"""
    if rl_path:
        return PPO.load(rl_path, device="cpu"), "rl"
    arch = config.get("model", {}).get("arch", "bev_cnn")
    net = build_model(arch, config)
    net.load_state_dict(torch.load(bc_path, map_location="cpu"))
    net.eval()
    return net, "bc"


def act(policy, kind, obs):
    """给定观测返回动作 (2,)。"""
    if kind == "rl":
        a, _ = policy.predict(obs, deterministic=True)
        return a
    return policy.predict(obs)[0]


def _record_state(env, backend, info):
    if backend == "carla":
        x, y, yaw = env._ego_pose()
        return float(x), float(y), float(yaw), float(info.get("speed", 0.0))
    return float(env._x), float(env._y), float(env._yaw), float(env._v)


def run_episode(config, policy, kind, direction, seed, backend="kinematic", record=False):
    """跑一集，返回记录 dict（success/reason/reward/steps/max_lateral/final_s，record 时含轨迹）。"""
    cfg = dict(config)
    cfg["scenario"] = dict(config.get("scenario", {}))
    if direction is not None:
        cfg["scenario"]["turn_direction"] = direction
    env = build_eval_env(cfg, backend, seed=seed)
    obs, _ = env.reset(seed=seed) if backend == "carla" else env.reset()
    done = False
    total_r = 0.0
    max_lat = 0.0
    traj, yaws, speeds, actions = [], [], [], []
    while not done:
        a = act(policy, kind, obs)
        obs, r, term, trunc, info = env.step(a)
        total_r += r
        done = term or trunc
        max_lat = max(max_lat, abs(float(info.get("lateral", 0.0))))
        if record:
            x, y, yaw, v = _record_state(env, backend, info)
            traj.append([x, y])
            yaws.append(yaw)
            speeds.append(v)
            actions.append([float(a[0]), float(a[1])])
    out = {
        "success": bool(info.get("success", False)),
        "reason": info.get("reason", "unknown"),
        "reward": float(total_r),
        "steps": int(env._step),
        "max_lateral": float(max_lat),
        "final_s": float(info.get("s", 0.0)),
    }
    if record:
        out["traj"] = traj
        out["yaw"] = yaws
        out["speed"] = speeds
        out["actions"] = actions
        out["cones"] = [[float(x), float(y)] for x, y in env.cones]
        out["path"] = [[float(x), float(y)] for x, y in env.path]
        out["goal"] = float(env.goal)
    if backend == "carla":
        env.close()
    return out


def evaluate(config, policy, kind, episodes, seed=2000, direction=None, backend="kinematic"):
    """跑 episodes 集，返回 (successes, reasons, avg_reward)。direction=None 用配置的转向。"""
    succ = 0
    reasons = {}
    total_r = 0.0
    for i in range(episodes):
        rec = run_episode(config, policy, kind, direction, seed + i, backend=backend)
        succ += int(rec["success"])
        reasons[rec["reason"]] = reasons.get(rec["reason"], 0) + 1
        total_r += rec["reward"]
    return succ, reasons, total_r / episodes


def run_cli(argv, default_backend="kinematic"):
    p = argparse.ArgumentParser(description="评估 BC/RL 策略（kinematic/carla）")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--backend", default=default_backend, choices=["kinematic", "carla"])
    p.add_argument("--use-rl", type=bool, default=None)
    p.add_argument("--bc", default=None)
    p.add_argument("--rl", default=None)
    p.add_argument("--episodes", type=int, default=None)
    args = p.parse_args(argv)
    config = load_config(args.config)
    ev = config["eval"]
    episodes = args.episodes or ev.get("episodes", 50)
    use_rl = args.use_rl if args.use_rl is not None else ev.get("use_rl", True)
    bc = args.bc or ev.get("bc_path")
    rl = args.rl or ev.get("rl_path")
    policy, kind = load_policy(config, bc, rl if use_rl else None)
    succ, reasons, avg_r = evaluate(config, policy, kind, episodes, backend=args.backend)
    print(f"[{kind}/{args.backend}] success rate: {succ}/{episodes} "
          f"({100.0 * succ / episodes:.1f}%)")
    print(f"avg episode reward: {avg_r:.2f}")
    print("termination reasons:", reasons)


def main():
    import sys

    run_cli(sys.argv[1:], "kinematic")


if __name__ == "__main__":
    main()
