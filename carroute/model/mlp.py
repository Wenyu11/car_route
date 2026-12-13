"""MLP 基线策略：BEV 降采样 + 自车状态 → 多层 MLP → 动作。

不改变 env/sensor；仅用 AdaptiveAvgPool2d 把 (H,W) BEV 降到 (d,d) 再展平。
"""
import torch
import torch.nn as nn

from carroute.model.base import BasePolicy


class MLPPolicy(BasePolicy):
    def __init__(self, bev_h=96, bev_w=96, state_dim=3, downsample=24,
                 hidden=256, action_dim=2):
        super().__init__()
        self.action_dim = action_dim
        self.downsample = downsample
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.pool = nn.AdaptiveAvgPool2d((downsample, downsample))
        flat = downsample * downsample
        self.net = nn.Sequential(
            nn.Linear(flat + state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        bev = obs["bev"]
        state = obs["state"]
        x = self.pool(bev).reshape(bev.shape[0], -1)
        return self.net(torch.cat([x, state], dim=1))

    @classmethod
    def from_config(cls, config):
        m = config.get("model", {})
        sensor = config.get("sensor", {})
        return cls(
            bev_h=m.get("bev_h", sensor.get("bev_h", 96)),
            bev_w=m.get("bev_w", sensor.get("bev_w", 96)),
            state_dim=m.get("state_dim", 3),
            downsample=m.get("mlp_downsample", 24),
            hidden=m.get("mlp_hidden", 256),
            action_dim=m.get("action_dim", 2),
        )
