"""实车日志 → 统一 schema 的转换（转向-only / 怠速行驶口径）。

实车数据（已与数据方确认）：
  - cones: (K,3) 锥桶自车系三维坐标（x 前、y 左、z 高；K ≤ 14，可不满），忽略 z 只用 (x,y)。
  - steer: 当前帧转向角（原始物理量），内部按 steer_scale 归一化到 [-1,1]。
  - 无油门/刹车、无车速信号：汽车怠速行驶，用固定怠速 v_idle 构造 state。

row 约定（可迭代，每项一个时间步 dict）：
  - cones: (K,3) 自车系三维坐标；或 cones_ego: (K,2) 二维（二选一）
  - steer: float 转向角（用 steer_scale 归一化；若已是 [-1,1] 归一值，steer_scale=1.0）
  - episode_id: 可选 int（同一 episode 内 state 用上一帧 steer 作 steer_prev，首帧为 0）
  - ts: 可选

输出 schema：bev (N,1,H,W) / state (N,2)=[v_idle/vmax, steer_prev] / action (N,1)=[steer_norm]。
"""
import numpy as np

from carroute.data.dataset import TransitionDataset
from carroute.data.schema import SCHEMA_VERSION
from carroute.simulated.sensor import rasterize_bev

DEFAULT_SENSOR = {
    "bev_h": 96, "bev_w": 96,
    "x_min": -6.0, "x_max": 16.0,
    "y_min": -16.0, "y_max": 16.0,
}


def ingest_real(rows, source="real", sensor_cfg=None, steer_scale=0.6,
                v_idle=1.5, v_max=5.0, meta_extra=None):
    sensor = {**DEFAULT_SENSOR, **(sensor_cfg or {})}
    bevs, states, actions, ep_ids = [], [], [], []
    prev_steer = {}  # episode_id -> 上一帧归一化 steer
    for row in rows:
        if "cones" in row:
            cones = np.asarray(row["cones"], dtype=np.float64)
            cones_xy = cones[:, :2] if cones.ndim == 2 else cones.reshape(-1, 3)[:, :2]
        else:
            cones_xy = np.asarray(row["cones_ego"], dtype=np.float64)
        steer = float(np.clip(float(row["steer"]) / steer_scale, -1.0, 1.0))
        ep = int(row.get("episode_id", 0))
        steer_prev = prev_steer.get(ep, 0.0)
        prev_steer[ep] = steer

        bevs.append(rasterize_bev(
            cones_xy,
            (sensor["bev_h"], sensor["bev_w"]),
            (sensor["x_min"], sensor["x_max"]),
            (sensor["y_min"], sensor["y_max"]),
        ))
        states.append(np.array([v_idle / v_max, steer_prev], dtype=np.float32))
        actions.append(np.array([steer], dtype=np.float32))
        ep_ids.append(ep)

    arrays = {
        "bev": np.stack(bevs).astype(np.float32),
        "state": np.stack(states).astype(np.float32),
        "action": np.stack(actions).astype(np.float32),
        "episode_id": np.array(ep_ids, dtype=np.int32),
    }
    meta = {"schema_version": SCHEMA_VERSION, "source": source,
            "transitions": len(actions), "action_dim": 1, "state_dim": 2,
            "steer_scale": steer_scale, "v_idle": v_idle}
    if meta_extra:
        meta.update(meta_extra)
    return TransitionDataset(arrays, meta)
