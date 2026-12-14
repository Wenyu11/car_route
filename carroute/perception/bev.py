import numpy as np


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
