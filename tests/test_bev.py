"""sensor (BEV 栅格化 + 噪声) 单元测试。"""
import numpy as np

from carroute.simulated.sensor import apply_detection_noise, build_observation, rasterize_bev


def _cfg():
    return dict(
        bev_h=96, bev_w=96,
        x_min=-6.0, x_max=16.0,
        y_min=-16.0, y_max=16.0,
        noise_std=0.0, dropout=0.0, max_range=0.0, fov_deg=360.0,
    )


def _cell(x, y, H=96, W=96, xr=(-6.0, 16.0), yr=(-16.0, 16.0)):
    xres = (xr[1] - xr[0]) / H
    yres = (yr[1] - yr[0]) / W
    r = min(H - 1, max(0, int((xr[1] - x) / xres)))
    c = min(W - 1, max(0, int((y - yr[0]) / yres)))
    return r, c


def test_rasterize_single_cone():
    grid = rasterize_bev(np.array([[5.0, 2.0]]), (96, 96), (-6.0, 16.0), (-16.0, 16.0))
    assert grid.shape == (1, 96, 96)
    r, c = _cell(5.0, 2.0)
    assert grid[0, r, c] == 1.0
    assert grid.sum() == 1.0


def test_rasterize_out_of_range_dropped():
    grid = rasterize_bev(np.array([[99.0, 0.0]]), (96, 96), (-6.0, 16.0), (-16.0, 16.0))
    assert grid.sum() == 0.0


def test_dropout_and_noise():
    rng = np.random.default_rng(0)
    cfg = dict(noise_std=0.05, dropout=0.0, max_range=0.0, fov_deg=360.0)
    cones = np.array([[1.0, 0.0], [2.0, 0.0]])
    out = apply_detection_noise(cones, rng, cfg)
    assert len(out) == 2
    assert not np.allclose(out, cones)  # 噪声已加

    cfg2 = dict(noise_std=0.0, dropout=1.0, max_range=0.0, fov_deg=360.0)
    out2 = apply_detection_noise(cones, rng, cfg2)
    assert len(out2) == 0


def test_range_filter():
    rng = np.random.default_rng(0)
    cfg = dict(noise_std=0.0, dropout=0.0, max_range=5.0, fov_deg=360.0)
    cones = np.array([[1.0, 0.0], [10.0, 0.0]])
    out = apply_detection_noise(cones, rng, cfg)
    assert len(out) == 1
    assert out[0, 0] == 1.0


def test_fov_filter():
    rng = np.random.default_rng(0)
    cfg = dict(noise_std=0.0, dropout=0.0, max_range=0.0, fov_deg=90.0)
    cones = np.array([[3.0, 0.0], [0.0, 3.0]])  # 正前方保留，正左(90°)裁掉
    out = apply_detection_noise(cones, rng, cfg)
    assert len(out) == 1


def test_build_observation_shape():
    rng = np.random.default_rng(0)
    obs = build_observation(np.array([[2.0, 1.0]]), np.array([1.5, 0.1, 0.2]), rng, _cfg())
    assert obs["bev"].shape == (1, 96, 96)
    assert obs["state"].shape == (3,)
