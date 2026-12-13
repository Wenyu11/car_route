"""历史状态 wrapper：为时序策略（GRU）维护最近 window 步的自车状态。

obs["history"] 形如 (T, state_dim)，含当前步；不足 window 步时按实际步数返回
（GRU 前向只取最后一隐态，长度可变）。state 已归一化到 [-1,1]。
"""
from collections import deque

import gymnasium as gym
import numpy as np


class HistoryWrapper(gym.Wrapper):
    def __init__(self, env, window=10, state_dim=3):
        super().__init__(env)
        self.window = int(window)
        self.state_dim = int(state_dim)
        self._buf = deque(maxlen=self.window)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._buf.clear()
        self._buf.append(np.asarray(obs["state"], dtype=np.float32))
        return self._add_history(obs), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self._buf.append(np.asarray(obs["state"], dtype=np.float32))
        return self._add_history(obs), reward, term, trunc, info

    def _add_history(self, obs):
        h = np.stack(list(self._buf)).astype(np.float32)  # (T, state_dim)
        out = dict(obs)
        out["history"] = h
        return out

    @property
    def observation_space(self):
        base = self.env.observation_space
        return gym.spaces.Dict({
            **base.spaces,
            "history": gym.spaces.Box(
                -1.0, 1.0, shape=(self.window, self.state_dim), dtype=np.float32
            ),
        })
