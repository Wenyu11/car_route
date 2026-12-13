"""SB3 训练回调：记录训练曲线 CSV（奖励/成功率/KL/std），供绘图脚本使用。"""
import csv
import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class TrainLogCallback(BaseCallback):
    """每个 rollout 结束记录一条训练曲线。"""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self._succ = 0
        self._eps = 0
        self._fh = None
        self._w = None

    def _on_training_start(self):
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        self._fh = open(self.path, "w", newline="")
        self._w = csv.writer(self._fh)
        self._w.writerow(
            ["timestep", "ep_rew_mean", "ep_len_mean", "success_rate",
             "approx_kl", "std", "explained_variance"]
        )

    def _on_step(self):
        # 两个环境每步都返回 success，只有终止步才算一集。
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "success" in info:
                self._eps += 1
                self._succ += int(bool(info["success"]))
        return True

    def _on_rollout_end(self):
        buf = getattr(self.model, "ep_info_buffer", None)
        n2v = getattr(self.model.logger, "name_to_value", {})
        rew = float(n2v.get("rollout/ep_rew_mean", float("nan")))
        leng = float(n2v.get("rollout/ep_len_mean", float("nan")))
        if rew != rew and buf:
            rew = float(np.mean([e["r"] for e in buf]))
        if leng != leng and buf:
            leng = float(np.mean([e["l"] for e in buf]))
        sr = (self._succ / self._eps) if self._eps else float("nan")
        kl = float(n2v.get("train/approx_kl", float("nan")))
        ev = float(n2v.get("train/explained_variance", float("nan")))
        std = n2v.get("train/std")
        if std is None:
            std = float(self.model.policy.log_std.detach().exp().mean())
        self._w.writerow([self.num_timesteps, rew, leng, sr, kl, std, ev])
        self._fh.flush()
        self._succ = 0
        self._eps = 0

    def _on_training_end(self):
        if self._fh:
            self._fh.close()
