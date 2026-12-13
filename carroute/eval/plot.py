"""把训练曲线（CSV）与评估报告（JSON）画成效果图。

输出（artifacts/）：
  fig_training.png      训练曲线：回报 / 成功率 / KL & 探索std
  fig_bc_curve.png      BC/DAgger 每 epoch train/val MSE
  fig_success.png       成功率对比柱状图（BC / RL-50k / RL-200k）
  fig_traj.png          俯视轨迹：参考路径 + 锥桶 + 实际轨迹（按速度着色）
  fig_traj_carla.png    CARLA 轨迹
  fig_imitation.png     模仿拟合诊断：预测 vs 专家散点 + 残差直方图
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ART = "artifacts"


def load_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ("", "nan") else np.nan) for k, v in r.items()})
    return rows


def moving_avg(x, k=5):
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")


def fig_training():
    rows = load_csv(os.path.join(ART, "rl_train_log.csv"))
    ts = np.array([r["timestep"] for r in rows])
    rew = np.array([r["ep_rew_mean"] for r in rows])
    sr = np.array([r["success_rate"] for r in rows])
    kl = np.array([r["approx_kl"] for r in rows])
    std = np.array([r["std"] for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    ax = axes[0]
    ax.plot(ts, rew, color="#7fb3d5", lw=1, alpha=0.7, label="每回合平均回报（原始）")
    if len(rew) > 5:
        ax.plot(ts[len(ts) - len(moving_avg(rew)):], moving_avg(rew), color="#1f618d", lw=2,
                label="滑动平均(5)")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("回合回报")
    ax.set_title("训练回报曲线")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(ts, sr * 100, color="#c0392b", lw=1.2, marker="o", ms=3)
    ax.set_xlabel("训练步数")
    ax.set_ylabel("成功率 (%)")
    ax.set_title("每轮 rollout 成功率（含探索噪声）")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    rp = os.path.join(ART, "eval_report.json")
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as f:
            rep = json.load(f)
        names = {"bc_carla": "BC", "rl_50k": "RL 50k", "rl_200k": "RL 200k"}
        lines = [f"{names[k]}（确定性）= {100 * rep[k]['overall']['success_rate']:.0f}%"
                 for k in names if k in rep]
        if lines:
            ax.text(0.02, 0.97, "\n".join(lines) + "\n（确定性评估，每方向 50 集）",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="round", fc="#fffbe6", ec="#d4ac0d", alpha=0.9))

    ax = axes[2]
    ax.plot(ts, kl, color="#27ae60", lw=1.2, marker="o", ms=3, label="approx_kl")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("approx_kl")
    ax.set_title("策略更新幅度 KL 与探索 std")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    std = np.where(std < 0, np.nan, std)
    ax2.plot(ts, std, color="#8e44ad", lw=1.2, linestyle="--", label="std")
    ax2.set_ylabel("探索 std")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    fig.tight_layout()
    out = os.path.join(ART, "fig_training.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def fig_bc_curve(log_path=None):
    """BC/DAgger 每 epoch train/val MSE 曲线。"""
    log_path = log_path or os.path.join(ART, "bc_train_log.csv")
    if not os.path.exists(log_path):
        print("缺少", log_path, "跳过 BC 损失曲线")
        return
    rows = load_csv(log_path)
    ep = np.array([r["epoch"] for r in rows])
    tr = np.array([r["train_loss"] for r in rows])
    va = np.array([r["val_loss"] for r in rows])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ep, tr, color="#1f618d", lw=1.5, marker="o", ms=3, label="train MSE")
    ax.plot(ep, va, color="#c0392b", lw=1.5, marker="o", ms=3, label="val MSE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE")
    ax.set_title("BC/DAgger 动作回归损失（train/val MSE）")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(ART, "fig_bc_curve.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def fig_success(report):
    names = [n for n in ["bc_carla", "rl_50k", "rl_200k"] if n in report]
    labels = {"bc_carla": "BC (CARLA示范)", "rl_50k": "RL 50k步", "rl_200k": "RL 200k步"}

    left = [100 * report[n]["left"]["success_rate"] for n in names]
    right = [100 * report[n]["right"]["success_rate"] for n in names]
    ov = [100 * report[n]["overall"]["success_rate"] for n in names]

    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w, left, w, label="左转", color="#3498db")
    b2 = ax.bar(x, right, w, label="右转", color="#e67e22")
    b3 = ax.bar(x + w, ov, w, label="总体", color="#95a5a6")
    for bars in (b1, b2, b3):
        for b in bars:
            ax.annotate(f"{b.get_height():.0f}%",
                        xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[n] for n in names])
    ax.set_ylabel("成功率 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("离线运动学环境：各策略成功率对比（每方向 50 集）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(ART, "fig_success.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def draw_traj(ax, t, title_prefix=""):
    cones = np.array(t["cones"])
    path = np.array(t["path"])
    p = np.array(t["traj"])
    sp = np.array(t["speed"])

    ax.scatter(cones[:, 0], cones[:, 1], s=28, marker="o", c="#e74c3c",
               edgecolors="k", linewidths=0.4, label="锥桶", zorder=3)
    ax.plot(path[:, 0], path[:, 1], "--", color="#2980b9", lw=1.6,
            label="参考路径/走廊中心线", zorder=2)
    sc = ax.scatter(p[:, 0], p[:, 1], c=sp, cmap="plasma", s=26, zorder=4,
                    edgecolors="none")
    ax.plot(p[:, 0], p[:, 1], color="k", lw=0.8, alpha=0.5, zorder=3)
    ax.scatter([p[0, 0]], [p[0, 1]], s=120, marker="s", c="#2ecc71", zorder=6,
               label="起点")
    ax.scatter([p[-1, 0]], [p[-1, 1]], s=180, marker="*", c="#f1c40f", zorder=6,
               label="终点")
    cb = ax.get_figure().colorbar(sc, ax=ax, shrink=0.85)
    cb.set_label("车速 (m/s)")

    ok = "成功" if t["success"] else f"失败({t['reason']})"
    d = t.get("direction")
    if not d:
        d = "left" if p[-1, 1] > 0 else "right"
    ax.set_title(f"{title_prefix}{'左转' if d == 'left' else '右转'} 直角转弯 —— {ok}，{t['steps']} 步")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)


def fig_traj(report):
    traj = report.get("traj", {})
    dirs = [d for d in ("left", "right") if d in traj]
    if not dirs:
        print("no trajectory data, skip fig_traj")
        return

    fig, axes = plt.subplots(1, len(dirs), figsize=(7 * len(dirs), 6.4))
    if len(dirs) == 1:
        axes = [axes]
    for ax, d in zip(axes, dirs):
        draw_traj(ax, traj[d], title_prefix="离线运动学 · ")

    fig.tight_layout()
    out = os.path.join(ART, "fig_traj.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def fig_traj_carla():
    path = os.path.join(ART, "carla_traj.json")
    if not os.path.exists(path):
        print("缺少 carla_traj.json，跳过 CARLA 轨迹图")
        return
    with open(path, encoding="utf-8") as f:
        traj = json.load(f)
    dirs = [d for d in ("left", "right") if d in traj]
    if not dirs:
        print("CARLA 轨迹为空，跳过")
        return
    fig, axes = plt.subplots(1, len(dirs), figsize=(7 * len(dirs), 6.4))
    if len(dirs) == 1:
        axes = [axes]
    for ax, d in zip(axes, dirs):
        t = dict(traj[d])
        t.setdefault("direction", d)
        draw_traj(ax, t, title_prefix="CARLA · ")
    fig.tight_layout()
    out = os.path.join(ART, "fig_traj_carla.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def fig_imitation_diag(config_path="configs/scenario.yaml", bc_path=None,
                       dataset_path=None, out=None, max_samples=2000):
    """模仿拟合诊断：预测 vs 专家散点 + 残差直方图（BC/DAgger）。"""
    bc_path = bc_path or os.path.join(ART, "bc.pt")
    dataset_path = dataset_path or os.path.join(ART, "demos.npz")
    if not (os.path.exists(bc_path) and os.path.exists(dataset_path)):
        print("缺少 BC 权重或示范数据，跳过模仿拟合诊断图")
        return
    import torch
    from carroute.common.config import load_config
    from carroute.eval.metrics import regression_metrics
    from carroute.model.registry import build_model

    cfg = load_config(config_path)
    net = build_model(cfg.get("model", {}).get("arch", "bev_cnn"), cfg)
    net.load_state_dict(torch.load(bc_path, map_location="cpu"))
    net.eval()
    d = np.load(dataset_path)
    n = len(d["bev"])
    idx = np.arange(n)
    if n > max_samples:
        idx = np.sort(np.random.default_rng(0).choice(n, max_samples, replace=False))
    bev = torch.from_numpy(d["bev"][idx].astype(np.float32))
    state = torch.from_numpy(d["state"][idx].astype(np.float32))
    with torch.no_grad():
        pred = net({"bev": bev, "state": state}).numpy()
    true = d["action"][idx].astype(np.float64)
    m = regression_metrics(true, pred)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, (ax, name) in enumerate(zip(axes, ["steer", "throttle"])):
        ax.scatter(true[:, i], pred[:, i], s=8, alpha=0.4, color="#2471a3")
        lo = min(true[:, i].min(), pred[:, i].min())
        hi = max(true[:, i].max(), pred[:, i].max())
        ax.plot([lo, hi], [lo, hi], "--", color="#c0392b", lw=1.2)
        ax.set_xlabel(f"专家 {name}")
        ax.set_ylabel(f"预测 {name}")
        ax.set_title(f"{name} 预测 vs 专家  (R²={m['per_dim'][name]['r2']:.3f})")
        ax.grid(alpha=0.3)
    res = (true - pred).reshape(-1)
    axes[2].hist(res, bins=60, color="#7dcea0", edgecolor="k", linewidth=0.3)
    axes[2].set_xlabel("残差 (expert - pred)")
    axes[2].set_title(f"动作残差直方图  (RMSE={m['joint']['rmse']:.4f})")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    out = out or os.path.join(ART, "fig_imitation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out, "| metrics:", m["joint"])


def main():
    if os.path.exists(os.path.join(ART, "rl_train_log.csv")):
        fig_training()
    else:
        print("缺少 rl_train_log.csv，跳过训练曲线")
    fig_bc_curve()
    rp = os.path.join(ART, "eval_report.json")
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as f:
            report = json.load(f)
        fig_success(report)
        fig_traj(report)
    else:
        print("缺少 eval_report.json，跳过评估图")
    fig_traj_carla()
    fig_imitation_diag()


if __name__ == "__main__":
    main()
