"""在 CARLA（或离线运动学环境）里随机复现 N 个「锥桶直角转弯」场景。

每个场景随机化：转向方向（左/右）、转弯半径、走廊半宽、锥桶间距、初始位姿噪声；
同一 `--seed` 下完全可复现，`--replay` 可按记录参数原样重跑。

用法：
  # CARLA：用训练好的 RL 策略随机跑 10 个场景，记录轨迹并出图
  python -m scripts.run_scenarios_carla --n 10 --seed 20241206 \
      --policy rl --rl artifacts/rl_carla_gpu.zip --plot
  # 用专家纯跟踪控制器（参考解）
  python -m scripts.run_scenarios_carla --n 10 --policy expert --plot
  # 不启 CARLA，先在离线运动学后端验证脚本（同一套接口）
  python -m scripts.run_scenarios_carla --n 10 --backend kinematic --policy expert --plot
  # 按记录参数原样复现同一批场景（验证可复现性）
  python -m scripts.run_scenarios_carla --replay artifacts/scenarios.json

说明：
  * CARLA 需先启动引擎（窗口模式，见 README §5）。
  * `--spectator` 默认开：镜头跟随自车，方便肉眼观察转弯过程。
  * 结果表字段：dir 方向、R 转弯半径、cw 走廊半宽、sp 锥桶间距、noise 初始位姿噪声。
"""
import argparse
import json
import os

import numpy as np
from carroute.eval.runner import act, symmetric_action, load_policy as load_checkpoint
from carroute.simulated.registry import build_env

from carroute.common.config import load_config
from carroute.simulated.scenarios import LAYOUT_RANGES, sample_layout

ART = "artifacts"


def load_policy(args, config=None):
    if args.policy == "expert":
        return None, "expert"
    rl = (args.rl or "artifacts/rl_carla_gpu.zip") if args.policy == "rl" else None
    return load_checkpoint(config or {}, args.bc or "artifacts/bc_carla.pt", rl)


def pick_action(policy, kind, obs):
    return act(policy, kind, obs)


def ego_pose(env):
    if hasattr(env, "_ego_pose"):
        return env._ego_pose()
    return float(env._x), float(env._y), float(env._yaw)


def follow_spectator(env):
    """镜头跟随自车（仅 CARLA）。失败静默忽略。"""
    world = getattr(env, "_world", None)
    if world is None or getattr(world, "vehicle", None) is None:
        return
    try:
        import carla

        spec = world.world.get_spectator()
        t = world.vehicle.get_transform()
        spec.set_transform(
            carla.Transform(
                t.location + carla.Location(x=-10.0, y=0.0, z=7.0),
                carla.Rotation(pitch=-22.0, yaw=t.rotation.yaw),
            )
        )
    except Exception:  # noqa: BLE001 - 无渲染/无 spectator 时忽略
        pass


def run_episode(env, policy, kind, ep_seed, layout, spectator):
    obs, _ = env.reset(seed=ep_seed, options={"layout": layout})
    direction = getattr(env, "_current_direction", None)
    traj, yaws, speeds, actions = [], [], [], []
    vertical_speeds = []
    max_lateral, total_r = 0.0, 0.0
    done = False
    while not done:
        if kind == "expert":
            a = env.expert_action()
        else:
            predict = symmetric_action if env.cfg.get("eval", {}).get("mirror") else pick_action
            a = predict(policy, kind, obs)
            if env.cfg.get("carla", {}).get("pi_speed", False):
                a = np.array([a[0], env.pi.control(env._speed())], dtype=np.float32)
        obs, r, term, trunc, info = env.step(a)
        total_r += float(r)
        x, y, yaw = ego_pose(env)
        traj.append([float(x), float(y)])
        yaws.append(float(yaw))
        speeds.append(float(info.get("speed", 0.0)))
        vertical_speeds.append(info.get("vertical_speed"))
        actions.append(np.asarray(a).reshape(-1).tolist())
        max_lateral = max(max_lateral, abs(float(info.get("lateral", 0.0))))
        if spectator:
            follow_spectator(env)
        done = term or trunc
    rec = {
        "direction": direction,
        "layout": {k: float(v) for k, v in layout.items()},
        "result": {
            "success": bool(info.get("success", False)),
            "reason": info.get("reason", "unknown"),
            "steps": int(len(traj)),
            "final_s": round(float(info.get("s", 0.0)), 3),
            "max_lateral": round(max_lateral, 3),
            "total_reward": round(total_r, 2),
        },
        "traj": {
            "traj": traj,
            "yaw": yaws,
            "speed": speeds,
            "vertical_speed": vertical_speeds,
            "actions": actions,
            "cones": np.asarray(env.cones).round(3).tolist(),
            "path": np.asarray(env.path).round(3).tolist(),
            "success": bool(info.get("success", False)),
            "reason": info.get("reason", "unknown"),
            "steps": int(len(traj)),
            "direction": direction,
        },
    }
    rec["result"]["steps"] = int(len(traj))
    return rec


def fmt_row(i, rec):
    lay, res = rec["layout"], rec["result"]
    tag = "OK " if res["success"] else "ERR"
    return (
        f"[{i:2d}] {tag} dir={rec['direction']:<5s} R={lay['turn_radius']:.2f} "
        f"cw={lay['corridor_half_width']:.2f} sp={lay['cone_spacing']:.2f} "
        f"noise={lay['entry_noise']:.3f} | steps={res['steps']:3d} "
        f"s={res['final_s']:5.2f} lat={res['max_lateral']:.2f} reason={res['reason']}"
    )


def draw_panel(ax, rec):
    from matplotlib import cm

    t = rec["traj"]
    cones = np.asarray(t["cones"])
    path = np.asarray(t["path"])
    p = np.asarray(t["traj"])
    sp = np.asarray(t["speed"])
    ax.scatter(cones[:, 0], cones[:, 1], s=14, c="#e74c3c", edgecolors="k",
               linewidths=0.3, zorder=3)
    ax.plot(path[:, 0], path[:, 1], "--", color="#2980b9", lw=1.2, zorder=2)
    sc = ax.scatter(p[:, 0], p[:, 1], c=sp, cmap="plasma", s=12, zorder=4,
                    edgecolors="none")
    ax.plot(p[:, 0], p[:, 1], color="k", lw=0.6, alpha=0.4, zorder=3)
    ax.scatter([p[0, 0]], [p[0, 1]], s=50, marker="s", c="#2ecc71", zorder=6)
    ax.scatter([p[-1, 0]], [p[-1, 1]], s=70, marker="*", c="#f1c40f", zorder=6)
    lay, res = rec["layout"], rec["result"]
    ok = "成功" if res["success"] else f"失败({res['reason']})"
    d = "左转" if rec["direction"] == "left" else "右转"
    ax.set_title(f"{d} R={lay['turn_radius']:.1f} {ok} {res['steps']}步",
                 fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=7)
    return sc


def make_figure(records, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    n = len(records)
    cols = 5 if n > 4 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    sc = None
    for ax in axes[n:]:
        ax.axis("off")
    for ax, rec in zip(axes, records):
        sc = draw_panel(ax, rec)
    fig.suptitle(f"随机 {n} 个锥桶直角转弯场景（CARLA 复现，颜色=车速）", fontsize=13)
    if sc is not None:
        fig.colorbar(sc, ax=axes[:n].tolist(), shrink=0.8, label="车速 (m/s)")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_path)


def main():
    p = argparse.ArgumentParser(description="随机复现 N 个锥桶直角转弯场景")
    p.add_argument("--n", type=int, default=10, help="场景个数（默认 10）")
    p.add_argument("--seed", type=int, default=20241206, help="随机种子（可复现）")
    p.add_argument("--policy", choices=["expert", "rl", "bc"], default="expert")
    p.add_argument("--bc", default=None)
    p.add_argument("--rl", default=None)
    p.add_argument("--backend", choices=["carla", "kinematic"], default="carla")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--out", default=os.path.join(ART, "scenarios.json"))
    p.add_argument("--replay", default=None, help="按记录 JSON 原样重放")
    p.add_argument("--no-jitter", action="store_true", help="只随机方向，不随机布局")
    p.add_argument("--spectator", action="store_true", default=True,
                   help="CARLA 下镜头跟随自车（默认开）")
    p.add_argument("--no-spectator", dest="spectator", action="store_false")
    p.add_argument("--plot", action="store_true", help="生成场景网格效果图")
    p.add_argument("--planar-speed", action="store_true", help="Use horizontal speed in CARLA")
    p.add_argument("--pi-speed", action="store_true", help="CARLA: policy steering + PI speed")
    p.add_argument("--mirror", action="store_true", help="Average original and mirrored policy actions")
    args = p.parse_args()

    config = load_config(args.config)
    config.setdefault("scenario", {})["turn_direction"] = "random"

    if args.planar_speed:
        config["carla"]["planar_speed"] = True
    if args.replay:
        with open(args.replay, encoding="utf-8") as f:
            data = json.load(f)
        records_in = data["episodes"]
        meta = data["meta"]
        args.seed = meta.get("seed", args.seed)
        args.policy = meta.get("policy", args.policy)
        args.pi_speed = args.pi_speed or meta.get("pi_speed", False)
        args.mirror = args.mirror or meta.get("mirror", False)
        if meta.get("planar_speed"):
            config["carla"]["planar_speed"] = True
        if args.policy in ("bc", "rl") and not getattr(args, args.policy):
            recorded = meta.get("checkpoint")
            if recorded and recorded != {"bc": "artifacts/bc_carla.pt", "rl": "artifacts/rl_carla_gpu.zip"}[args.policy]:
                p.error(f"Replay requires --{args.policy} {recorded} or another explicit checkpoint")
        policy, kind = load_policy(args, config)
        n = len(records_in)
        backend = data["meta"].get("backend", args.backend)
        print(f"replay {n} 个场景（原 seed={data['meta'].get('seed')}，后端={backend}）")
        seeds = [r["seed"] for r in records_in]
        layouts = [r["layout"] for r in records_in]
    else:
        policy, kind = load_policy(args, config)
        backend = args.backend
        n = args.n
        rng = np.random.default_rng(args.seed)
        seeds, layouts = [], []
        for _ in range(n):
            s = int(rng.integers(0, 2**31 - 1))
            seeds.append(s)
            layouts.append(sample_layout(np.random.default_rng(s)) if not args.no_jitter
                          else {k: float(config["scenario"].get(k, default))
                                for k, default in (("turn_radius", 5.0),
                                                   ("corridor_half_width", 2.5),
                                                   ("cone_spacing", 1.0))})
        print(f"随机 {n} 个场景，base seed={args.seed}，策略={kind}，后端={args.backend}")

    if args.mirror:
        if kind == "expert" or config["sensor"]["y_min"] != -config["sensor"]["y_max"]:
            p.error("--mirror requires a policy and symmetric lateral BEV bounds")
        config["eval"]["mirror"] = True
    if args.pi_speed:
        if backend != "carla" or kind == "expert":
            p.error("--pi-speed requires a CARLA BC or RL policy")
        config["carla"]["pi_speed"] = True
    env = build_env(config, backend, seed=seeds[0] if seeds else 0)
    records = []
    try:
        for i, (s, lay) in enumerate(zip(seeds, layouts)):
            rec = run_episode(env, policy, kind, s, lay, args.spectator)
            rec["seed"] = s
            rec["idx"] = i
            records.append(rec)
            print(fmt_row(i, rec))
    finally:
        env.close()

    ok = sum(1 for r in records if r["result"]["success"])
    print(f"\n成功率: {ok}/{len(records)} ({100.0 * ok / len(records):.0f}%)")
    print("左转: %d/%d  右转: %d/%d" % (
        sum(1 for r in records if r["direction"] == "left" and r["result"]["success"]),
        sum(1 for r in records if r["direction"] == "left"),
        sum(1 for r in records if r["direction"] == "right" and r["result"]["success"]),
        sum(1 for r in records if r["direction"] == "right"),
    ))

    out = args.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    data = {
        "meta": {
            "n": len(records), "seed": args.seed, "policy": kind,
            "backend": backend, "config": args.config,
            "layout_ranges": LAYOUT_RANGES,
            "pi_speed": args.pi_speed, "mirror": args.mirror,
            "planar_speed": config["carla"].get("planar_speed", False),
            "checkpoint": ((args.rl or "artifacts/rl_carla_gpu.zip") if kind == "rl"
                           else (args.bc or "artifacts/bc_carla.pt") if kind == "bc" else None),
        },
        "episodes": records,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print("saved", out)

    if args.plot:
        make_figure(records, os.path.join(ART, "fig_scenarios.png"))


if __name__ == "__main__":
    main()
