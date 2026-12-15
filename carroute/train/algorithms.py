"""Versioned training contracts shared between Studio and CLI."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

from carroute.model.steering import SteeringCNN
from carroute.train.ppo import ARCH

ALGORITHMS = {"bc": "BC", "dagger": "DAgger", "ppo": "PPO"}
PIPELINES = {
    "bc": ["bc"],
    "dagger": ["dagger"],
    "bc_dagger": ["bc", "dagger"],
    "ppo": ["ppo"],
    "bc_ppo": ["bc", "ppo"],
    "bc_dagger_ppo": ["bc", "dagger", "ppo"],
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Dagger(Strict):
    rounds: int = Field(5, ge=1, le=25)
    pairs: int = Field(10, ge=1, le=50)
    epochs: int = Field(3, ge=1, le=100)
    first: int = Field(40000, ge=0, le=1000000000)
    beta: float = Field(0.5, ge=0, le=1)
    decay: float = Field(0.5, ge=0, le=1)
    learning_rate: float = Field(0.0001, gt=0, le=0.1)


class Reward(Strict):
    outcome: float = Field(10, gt=0, le=100)
    gap: float = Field(2, ge=0, le=100)
    heading: float = Field(1, ge=0, le=100)
    smooth: float = Field(0.1, ge=0, le=100)
    progress: float = Field(1, ge=0, le=100)


class PPO(Strict):
    steps: int = Field(10240, ge=8, le=1000000)
    rollout: int = Field(512, ge=8, le=4096)
    batch: int = Field(64, ge=2, le=512)
    first: int = Field(120000, ge=0, le=1000000000)
    learning_rate: float = Field(0.0003, gt=0, le=0.1)
    reward: Reward = Field(default_factory=Reward)

    @model_validator(mode="after")
    def valid(self):
        if self.steps % self.rollout or self.rollout % self.batch:
            raise ValueError("总步数须为采集步数的整数倍，采集步数须为批量的整数倍")
        return self


class Pipeline(Strict):
    target: Literal["trajectory", "steering", "planning"] = "trajectory"
    method: str = "bc"
    dagger: Dagger = Field(default_factory=Dagger)
    ppo: PPO = Field(default_factory=PPO)
    transfer_encoder: bool = False

    @model_validator(mode="after")
    def valid(self):
        if self.method not in PIPELINES or ("ppo" in self.method) != (self.target == "planning"):
            raise ValueError("学习目标和训练算法不兼容")
        if self.transfer_encoder and (self.target != "steering" or not self.method.startswith("bc")):
            raise ValueError("仅直接转向 BC 支持迁移编码器")
        return self

    def preflight(self, cfg, settings, initial, members, test):
        if "steering" not in cfg["vehicle"]:
            raise ValueError("请使用工作台逐轮车型")
        if self.method in ("ppo", "dagger") and initial is None:
            raise ValueError("单独运行 DAgger 或 PPO 需要已有权重")
        if self.transfer_encoder and initial is None:
            raise ValueError("请选择轨迹编码器来源")
        if self.target == "steering" and any(k.startswith("real/") for k in members):
            raise ValueError("当前实车行程没有专家请求角，请选仿真行程")
        if self.target == "steering" and settings["objective"] != "smooth_l1":
            raise ValueError("转向监督使用 Smooth L1")
        expected = SteeringCNN.architecture if self.target == "steering" else settings["architecture"]
        if initial is not None:
            if self.transfer_encoder:
                expected = "rear_xy_v1"
            if initial != expected or initial == ARCH:
                raise ValueError("父模型和学习目标不兼容")
        seen = {int(k[4:].split("@")[0]) for k in members if k.startswith("sim/")}
        reserved = set(range(97000, 97030)) | set(range(98000, 98030))
        if test:
            reserved.update(range(test["seed"], test["seed"] + test["pairs"]))
        if seen & reserved:
            raise ValueError("训练数据与评估种子重叠")
        if "dagger" in self.method:
            d = self.dagger
            extra = set(range(d.first, d.first + d.rounds * d.pairs))
            if extra & (reserved | seen):
                raise ValueError("DAgger 布局与已有行程或验收种子重复")
            seen.update(extra)
        if "ppo" in self.method:
            from importlib.util import find_spec

            if not find_spec("stable_baselines3") or not find_spec("gymnasium"):
                raise ValueError("请先安装 requirements-ppo.txt")
            p = self.ppo
            if any(p.first <= i < p.first + p.steps * 5 + 6 for i in seen | reserved):
                raise ValueError("PPO 采样范围与已有行程或评估种子重叠")
