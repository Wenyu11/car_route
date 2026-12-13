"""训练器基类：统一 train / save / load 接口。"""
from abc import ABC, abstractmethod


class Trainer(ABC):
    name = "base"

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def train(self, *args, **kwargs):
        """执行训练，返回训练产物（通常是策略模型）。"""

    def save(self, path):
        raise NotImplementedError(f"{self.__class__.__name__}.save 未实现")

    @classmethod
    def load(cls, path, **kwargs):
        raise NotImplementedError(f"{cls.__name__}.load 未实现")
