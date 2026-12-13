"""SB3 特征提取器：复用 BC 训练好的 BevEncoder/StateEncoder。

供 PPO("MultiInputPolicy", policy_kwargs={'features_extractor_class': ...}) 使用，
从而实现「BC 预训练特征 → RL 热启动」。
"""
import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from carroute.model.bev_cnn import BevEncoder, StateEncoder


class CarRouteFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict,
                 bev_out=128, state_out=32):
        bev_space = observation_space["bev"]
        state_space = observation_space["state"]
        h, w = bev_space.shape[1], bev_space.shape[2]
        # 必须先初始化 Module 基类，再挂 nn.Module 子模块
        super().__init__(observation_space, features_dim=bev_out + state_out)
        self.bev_encoder = BevEncoder(1, h, w, bev_out)
        self.state_encoder = StateEncoder(state_space.shape[0], state_out)

    def forward(self, observations):
        bev = observations["bev"]
        state = observations["state"]
        b = self.bev_encoder(bev)
        s = self.state_encoder(state)
        return torch.cat([b, s], dim=1)
