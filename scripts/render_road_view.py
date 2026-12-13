"""在 CARLA 里用「俯视/鸟瞰相机」把锥桶直角转弯场景渲染到真实路面上。

每个场景：自车顶挂一个竖直朝下的 RGB 相机（pitch=-90，纯俯视），
沿轨迹抓取若干帧，把「真实路面 + 道路标线 + 锥桶 + 自车」拼成一张网格图。

用法：
  # 随机跑 4 个场景（左/右转混合），RL 策略，出路面俯视图
  python -m scripts.render_road_view --n 4 --seed 20241206 \
      --rl artifacts/rl_carla_gpu.zip --out artifacts/fig_road_view.png
  # 用专家控制器做参考
  python -m scripts.render_road_view --n 2 --policy expert
  # 只跑左转/右转
  python -m scripts.render_road_view --direction left --n 2
"""
import argparse
import os

import numpy as np

from carroute.common.config import load_config
from scripts.run_scenarios_carla import (
    build_env, load_policy, sample_layout, apply_layout, pick_action, ego_pose,
)

ART = "artifacts"
CAM_HEIGHT = 12.0     # 相机离车顶高度（m）
CAM_FOV = 90.0        # 俯视 FOV（度）
CAM_SIZE = (640, 640)  # 帧尺寸
MILESTONES = [5, 20, 35, 50]  # 在哪些步抓帧（转弯全程约 45–70 步）


def wait_frame(world, timeout=5.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        if world.latest_frame is not None:
            return world.latest_frame
        time.sleep(0.05)
    return None


def run_and_capture(env, policy, kind, ep_seed, layout, direction):
    apply_layout(env, layout)
    obs, _ = env.reset(seed=ep_seed)
    world = env._world
    world.attach_topdown_camera(height=CAM_HEIGHT, pitch=-90.0,
                                fov=CAM_FOV, image_size=CAM_SIZE)
    frames = []  # (frame, step, s, speed, yaw)
    done = False
    step = 0
    while not done:
        a = env.expert_action() if kind == "expert" else pick_action(policy, kind, obs)
        obs, r, term, trunc, info = env.step(a)
        step += 1
        x, y, yaw = ego_pose(env)
        if step in MILESTONES:
            f = wait_frame(world)
            if f is not None:
                frames.append((f, step, float(info.get("s", 0.0)),
                               float(info.get("speed", 0.0)), float(yaw)))
        done = term or trunc
    f = wait_frame(world, timeout=2.0)
    if f is not None:
        frames.append((f, step, float(info.get("s", 0.0)),
                       float(info.get("speed", 0.0)), float(yaw)))
    return frames, info


def make_figure(scenes, out_path):
    """scenes: list of (direction, success, frames)。每行一个场景、每列一个抓帧时刻。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    n_rows = len(scenes)
    n_cols = max(len(fs) for _, _, fs in scenes)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.2 * n_cols, 3.4 * n_rows),
                             squeeze=False)
    for r, (direction, success, frames) in enumerate(scenes):
        d = "左转" if direction == "left" else "右转"
        ok = "成功" if success else "失败"
        for c in range(n_cols):
            ax = axes[r, c]
            if c < len(frames):
                frame, step, s, speed, yaw = frames[c]
                ax.imshow(frame)
                ax.set_title(f"{d}·{ok} | 步{step} s={s:.1f}m v={speed:.2f} 航向{yaw:.0f}°",
                             fontsize=9)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("锥桶直角转弯 · CARLA 真实路面俯视图（自车顶俯视相机，pitch=-90°）",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_path)


def main():
    p = argparse.ArgumentParser(description="CARLA 真实路面俯视图")
    p.add_argument("--n", type=int, default=4, help="场景个数")
    p.add_argument("--seed", type=int, default=20241206)
    p.add_argument("--direction", choices=["left", "right", "random"], default="random")
    p.add_argument("--policy", choices=["expert", "rl", "bc"], default="rl")
    p.add_argument("--rl", default=None)
    p.add_argument("--bc", default=None)
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--out", default=os.path.join(ART, "fig_road_view.png"))
    args = p.parse_args()

    config = load_config(args.config)
    config.setdefault("scenario", {})["turn_direction"] = args.direction

    policy, kind = load_policy(args)
    rng = np.random.default_rng(args.seed)
    seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(args.n)]
    layouts = [sample_layout(np.random.default_rng(s)) for s in seeds]

    env = build_env(config, "carla", seed=seeds[0])
    scenes = []
    try:
        for i, (s, lay) in enumerate(zip(seeds, layouts)):
            # 方向由 env 的 random/固定逻辑决定；这里读 reset 后实际方向
            frames, info = run_and_capture(env, policy, kind, s, lay, args.direction)
            direction = getattr(env, "_current_direction", args.direction)
            success = bool(info.get("success", False))
            scenes.append((direction, success, frames))
            print(f"[{i}] {direction} success={success} frames={len(frames)} "
                  f"steps={info.get('s', 0):.1f}m")
    finally:
        env.close()

    make_figure(scenes, args.out)


if __name__ == "__main__":
    main()
