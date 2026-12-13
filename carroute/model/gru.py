"""GRU 时序策略：过去自车状态序列 + 当前 BEV 上下文 → GRU → 动作。

obs["history"] 形如 (N, T, state_dim)，由 simulated/history.py 的 wrapper 维护；
缺省时退化为单步（当前状态）。
"""
import torch
import torch.nn as nn

from carroute.model.base import BasePolicy
from carroute.model.bev_cnn import BevEncoder


class GruPolicy(BasePolicy):
    def __init__(self, state_dim=3, bev_h=96, bev_w=96, bev_out=64,
                 gru_hidden=128, num_layers=1, action_dim=2):
        super().__init__()
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.gru_hidden = gru_hidden
        self.num_layers = num_layers
        self.bev_encoder = BevEncoder(1, bev_h, bev_w, bev_out)
        self.gru = nn.GRU(state_dim + bev_out, gru_hidden, num_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(gru_hidden, gru_hidden),
            nn.ReLU(),
            nn.Linear(gru_hidden, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        state = obs["state"]                # (N, state_dim)
        bev = obs["bev"]                    # (N,1,H,W)
        history = obs.get("history", None)  # (N, T, state_dim) 或 None
        b = self.bev_encoder(bev)           # (N, bev_out)
        if history is None:
            history = state.unsqueeze(1)    # (N,1,state_dim)
        t = history.shape[1]
        ctx = b.unsqueeze(1).expand(-1, t, -1)  # (N,T,bev_out)
        inp = torch.cat([history, ctx], dim=2)  # (N,T,state_dim+bev_out)
        out, _ = self.gru(inp)
        return self.head(out[:, -1, :])

    def reset(self):
        """返回零隐藏态（rollout 时显式重置用）。"""
        return torch.zeros(self.num_layers, 1, self.gru_hidden)

    @classmethod
    def from_config(cls, config):
        m = config.get("model", {})
        sensor = config.get("sensor", {})
        return cls(
            state_dim=m.get("state_dim", 3),
            bev_h=m.get("bev_h", sensor.get("bev_h", 96)),
            bev_w=m.get("bev_w", sensor.get("bev_w", 96)),
            bev_out=m.get("bev_out", 64),
            gru_hidden=m.get("gru_hidden", 128),
            num_layers=m.get("gru_layers", 1),
            action_dim=m.get("action_dim", 2),
        )
