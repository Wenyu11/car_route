"""策略基类：统一 forward / predict / from_config 接口。"""
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn


class BasePolicy(nn.Module, ABC):
    """所有策略架构的公共接口。

    forward(obs) 返回动作均值张量 (N, action_dim)；
    predict(obs) 在 eval() 下确定性前向，返回 numpy 动作 (N, action_dim)。
    """

    action_dim: int = 2

    @abstractmethod
    def forward(self, obs: dict) -> torch.Tensor:
        """obs: {'bev': (N,1,H,W), 'state': (N,state_dim), ...} → (N, action_dim)。"""

    @torch.no_grad()
    def predict(self, obs: dict) -> np.ndarray:
        """确定性动作，返回 numpy (N, action_dim)。

        输入约定：torch 张量视为已批；numpy 数组视为单个未批样本（自动补 batch 维）。
        """
        training = self.training
        self.eval()
        try:
            batched = {k: self._as_tensor(v) for k, v in obs.items()}
            out = self.forward(batched)
        finally:
            if training:
                self.train()
        return out.detach().cpu().numpy()

    @staticmethod
    def _as_tensor(x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
            return x if x.dim() == 0 else x.unsqueeze(0)
        if isinstance(x, torch.Tensor):
            return x.float()
        return torch.as_tensor(x, dtype=torch.float32)

    @classmethod
    def from_config(cls, config) -> "BasePolicy":
        """从（合并后的）全量配置构建实例；子类覆写。"""
        raise NotImplementedError(f"{cls.__name__}.from_config 未实现")
