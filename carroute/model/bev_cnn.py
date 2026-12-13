"""策略网络：BEV-CNN + 自车状态 MLP → 动作均值。

纯 torch，无 SB3/gymnasium 依赖，便于离线单测与 BC 训练。
动作空间 = [steer, throttle] ∈ [-1,1]。
"""
import torch
import torch.nn as nn

from carroute.model.base import BasePolicy


class BevEncoder(nn.Module):
    """BEV 占据图 (N,1,H,W) → (N,out_dim)。"""

    def __init__(self, in_channels=1, h=96, w=96, out_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, h, w)
            feat_dim = self.features(dummy).shape[1]
        self.fc = nn.Linear(feat_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, x):
        return self.fc(self.features(x))


class StateEncoder(nn.Module):
    """自车状态 (N,state_dim) → (N,out_dim)。"""

    def __init__(self, state_dim=3, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, out_dim),
            nn.ReLU(),
        )
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


class ActionNet(BasePolicy):
    """BEV + 状态 → 连续动作均值，维数由 action_dim 决定。

    forward(obs) 接受 dict{'bev': (N,1,H,W), 'state': (N,state_dim)}。
    action_dim=2 时输出 [steer, throttle]；action_dim=1 时仅输出 [steer]（实车转向-only）。
    """

    action_dim = 2

    def __init__(self, bev_h=96, bev_w=96, state_dim=3,
                 bev_out=128, state_out=32, hidden=128, action_dim=2):
        super().__init__()
        self.action_dim = action_dim
        self.bev_encoder = BevEncoder(1, bev_h, bev_w, bev_out)
        self.state_encoder = StateEncoder(state_dim, state_out)
        self.head = nn.Sequential(
            nn.Linear(bev_out + state_out, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, obs):
        bev = obs["bev"]
        state = obs["state"]
        b = self.bev_encoder(bev)
        s = self.state_encoder(state)
        return self.head(torch.cat([b, s], dim=1))

    @classmethod
    def from_config(cls, config):
        m = config.get("model", {})
        sensor = config.get("sensor", {})
        return cls(
            bev_h=m.get("bev_h", sensor.get("bev_h", 96)),
            bev_w=m.get("bev_w", sensor.get("bev_w", 96)),
            state_dim=m.get("state_dim", 3),
            bev_out=m.get("bev_out", 128),
            state_out=m.get("state_out", 32),
            hidden=m.get("hidden", 128),
            action_dim=m.get("action_dim", 2),
        )


# 架构别名：注册表与文档统一用 "bev_cnn"
BevCnnPolicy = ActionNet
