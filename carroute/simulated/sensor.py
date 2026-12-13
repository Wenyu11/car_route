"""锥桶坐标观测：ego 系变换、检测噪声模拟、BEV 栅格化。"""
import numpy as np


def apply_detection_noise(cone_ego, rng, cfg):
    """在 ego 系锥桶坐标上模拟激光雷达检测的缺陷（sim2real 噪声）。

    cone_ego: (M,2) ego 系坐标 (x 前, y 左)。
    cfg 键: noise_std, dropout, max_range, fov_deg。
    返回过滤后的 (M',2) 坐标（只保留被「检测到」的锥桶）。
    """
    cone_ego = np.asarray(cone_ego, dtype=np.float64)
    if len(cone_ego) == 0:
        return cone_ego

    if cfg.get("noise_std", 0.0) > 0:
        cone_ego = cone_ego + rng.normal(0.0, cfg["noise_std"], size=cone_ego.shape)

    dropout = cfg.get("dropout", 0.0)
    if dropout > 0:
        keep = rng.random(len(cone_ego)) > dropout
        cone_ego = cone_ego[keep]

    max_range = cfg.get("max_range", 0.0)
    if max_range > 0:
        dist = np.linalg.norm(cone_ego, axis=1)
        cone_ego = cone_ego[dist <= max_range]

    fov = cfg.get("fov_deg", 360.0)
    if fov < 360.0:
        ang = np.degrees(np.arctan2(cone_ego[:, 1], cone_ego[:, 0]))
        cone_ego = cone_ego[np.abs(ang) <= fov / 2.0]

    return cone_ego


def rasterize_bev(cone_ego, bev_size, x_range, y_range):
    """把 ego 系锥桶坐标栅格化成 BEV 占据图。

    bev_size: (H, W)。x_range: (x_min, x_max) 前进方向范围。
    y_range: (y_min, y_max) 左侧方向范围。
    图像约定：行 = 纵向（上方 = 前方远），列 = 横向（左 = 左列）。
    返回 (1, H, W) float32（锥桶所在格为 1，否则 0）。
    """
    H, W = bev_size
    x_min, x_max = x_range
    y_min, y_max = y_range
    grid = np.zeros((H, W), dtype=np.float32)
    xres = (x_max - x_min) / H
    yres = (y_max - y_min) / W
    for (x, y) in cone_ego:
        if x_min <= x <= x_max and y_min <= y <= y_max:
            r = int((x_max - x) / xres)
            c = int((y - y_min) / yres)
            r = min(H - 1, max(0, r))
            c = min(W - 1, max(0, c))
            grid[r, c] = 1.0
    return grid[None, ...]


def build_observation(cone_ego, ego_state, rng, cfg):
    """构造完整观测 dict。

    cone_ego: (M,2) ego 系锥桶坐标（已含真值，函数内部叠加噪声）。
    ego_state: [speed, steer, throttle]（原始物理量，env 负责归一化后传入）。
    返回 {'bev': (1,H,W) float32, 'state': (3,) float32}。
    """
    cone_ego = apply_detection_noise(np.asarray(cone_ego, dtype=np.float64), rng, cfg)
    bev = rasterize_bev(
        cone_ego,
        (cfg["bev_h"], cfg["bev_w"]),
        (cfg["x_min"], cfg["x_max"]),
        (cfg["y_min"], cfg["y_max"]),
    )
    state = np.asarray(ego_state, dtype=np.float32)
    return {"bev": bev, "state": state}
