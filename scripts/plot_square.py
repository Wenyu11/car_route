"""Render the first pair of actual CARLA trajectories from a --traces report."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from carroute.common.config import load_config
from carroute.scenarios.square_turn import build_scenario


def plot(report, out):
    rows = json.loads(report.read_text(encoding="utf8"))["episodes"][:2]
    if len(rows) < 2 or not all("trace" in row for row in rows):
        raise ValueError("Run carroute.eval.square with --traces and at least one pair.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), facecolor="#f5f7fa")
    cfg = load_config("configs/square.yaml")["scenario"]
    for ax, row in zip(axes, rows):
        sc = build_scenario({**cfg, **row["layout"], "turn_direction": row["direction"]})
        a, b = sc["left_edge"], sc["right_edge"]
        ax.fill(*np.vstack((a, b[::-1])).T, color="white")
        ax.plot(*sc["reference_path"].T, "--", color="#afbfd2", lw=1.4)
        ax.scatter(*sc["cones"].T, s=28, color="#dc641b", zorder=4)
        trace = np.array(row["trace"])
        ax.plot(*trace[:, :2].T, color="#006e72", lw=2.4, zorder=3)
        for frac in (.22, .54, .87):
            x, y, yaw = trace[int(frac*len(trace)), :3]
            c, s = np.cos(yaw), np.sin(yaw)
            shape = np.array([[-2.37,-1.08],[2.42,-1.08],[2.42,1.08],[-2.37,1.08]])
            ax.add_patch(Polygon(shape @ [[c,s],[-s,c]] + [x,y],
                                 facecolor="#c0ece6", edgecolor="#006e72", alpha=.68))
        ax.set_title(f"{row['direction'].upper()}    /    {row['reason'].upper()}",
                     loc="left", fontsize=13, weight="bold", color="#123049")
        ax.set_aspect("equal")
        ax.set_facecolor("#f5f7fa")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors="#506478")
    fig.suptitle(f"CARLA Town04    /    Strict 90° turns    /    Seed {rows[0]['seed']}",
                 x=.055, ha="left", color="#123049", fontsize=17, weight="bold")
    fig.text(.055, .025, "Orange: cones      Dashed: corridor center      Teal: vehicle origin and approximate footprint", color="#355466")
    fig.tight_layout(rect=(0,.06,1,.94), w_pad=3)
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts/square.png"))
    args = p.parse_args()
    plot(args.report, args.out)
