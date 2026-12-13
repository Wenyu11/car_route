"""实车日志 → 统一 schema 的转换骨架。

约定输入 rows（可迭代，每项一个时间步 dict）：
  - cones_ego: (K,2) 锥桶自车系坐标（x 前、y 左，米）
  - state: (3,) [v/vmax, steer, throttle]（已归一化）
  - action: (2,) [steer_cmd, throttle_cmd]（归一化到 [-1,1]）
  - episode_id: 可选 int
  - bev: 可选，缺省由 cones_ego 栅格化生成

具体实车数据格式确定后，替换读入端（传 rows）即可接入，输出 schema 不变。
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


def ingest_real(rows, source="real", sensor_cfg=None, meta_extra=None):
    sensor = {**DEFAULT_SENSOR, **(sensor_cfg or {})}
    bevs, states, actions, ep_ids = [], [], [], []
    for row in rows:
        states.append(np.asarray(row["state"], dtype=np.float32))
        actions.append(np.asarray(row["action"], dtype=np.float32))
        ep_ids.append(int(row.get("episode_id", 0)))
        if "bev" in row:
            bevs.append(np.asarray(row["bev"], dtype=np.float32))
        else:
            cones = np.asarray(row["cones_ego"], dtype=np.float64)
            bevs.append(rasterize_bev(
                cones,
                (sensor["bev_h"], sensor["bev_w"]),
                (sensor["x_min"], sensor["x_max"]),
                (sensor["y_min"], sensor["y_max"]),
            ))
    arrays = {
        "bev": np.stack(bevs).astype(np.float32),
        "state": np.stack(states).astype(np.float32),
        "action": np.stack(actions).astype(np.float32),
        "episode_id": np.array(ep_ids, dtype=np.int32),
    }
    meta = {"schema_version": SCHEMA_VERSION, "source": source,
            "transitions": len(actions)}
    if meta_extra:
        meta.update(meta_extra)
    return TransitionDataset(arrays, meta)
