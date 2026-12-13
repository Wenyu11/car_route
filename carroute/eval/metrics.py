"""评估指标：回归（MSE/MAE/RMSE/R²）与闭环（成功率/回报/终止原因）。"""
from collections import Counter

import numpy as np


def _r2(t, p):
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    return float("nan") if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot


def _dim_metrics(t, p):
    return {
        "mse": float(np.mean((t - p) ** 2)),
        "mae": float(np.mean(np.abs(t - p))),
        "rmse": float(np.sqrt(np.mean((t - p) ** 2))),
        "r2": _r2(t, p),
    }


def regression_metrics(y_true, y_pred, dim_names=("steer", "throttle")):
    """预测 vs 标签的回归指标。

    y_true / y_pred: (N,) 或 (N, D)。2D 且列数匹配时额外给出 per_dim 分解；
    标签方差≈0 时 r2 记为 NaN（并应在报告中标注）。
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    out = {"joint": _dim_metrics(y_true.reshape(-1), y_pred.reshape(-1))}
    if y_true.ndim == 2 and y_true.shape[1] == len(dim_names):
        out["per_dim"] = {
            name: _dim_metrics(y_true[:, i], y_pred[:, i])
            for i, name in enumerate(dim_names)
        }
    return out


def closed_loop_metrics(episodes):
    """闭环评估汇总：episodes 为 run_episode 返回的记录列表。"""
    eps = list(episodes)
    n = len(eps)
    if n == 0:
        return {"episodes": 0, "success": 0, "success_rate": float("nan")}
    succ = sum(bool(e.get("success", False)) for e in eps)
    reasons = Counter(e.get("reason", "unknown") for e in eps)
    return {
        "episodes": n,
        "success": succ,
        "success_rate": succ / n,
        "reasons": dict(reasons),
        "avg_reward": float(np.mean([e.get("reward", 0.0) for e in eps])),
        "avg_steps": float(np.mean([e.get("steps", 0) for e in eps])),
        "avg_max_lateral": float(np.mean([e.get("max_lateral", 0.0) for e in eps])),
    }
