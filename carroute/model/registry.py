"""Only registered Python implementations may be selected by a recipe or checkpoint."""
import json

import numpy as np

from carroute.model.pooled_mlp import PooledMLP
from carroute.model.trajectory import RearTrajectory, TrajectoryModel

DEFAULT_MODEL = RearTrajectory.architecture
MODELS: dict[str, type[TrajectoryModel]] = {}
for cls in (RearTrajectory, PooledMLP):
    if not cls.architecture or cls.architecture in MODELS or not cls.title:
        raise ValueError(f"Invalid or duplicate architecture {cls.architecture}")
    MODELS[cls.architecture] = cls


def create_model(architecture, sensor, spec) -> TrajectoryModel:
    if not isinstance(architecture, str) or architecture not in MODELS:
        raise ValueError("未知模型架构，请检查代码版本与模型注册表")
    return MODELS[architecture](sensor, spec)


def load_model(path, sensor, spec) -> TrajectoryModel:
    with np.load(path, allow_pickle=False) as data:
        if "contract" not in data:
            raise ValueError("缺少轨迹模型契约")
        contract = json.loads(str(data["contract"]))
    if not isinstance(contract, dict):
        raise ValueError("无效的轨迹模型契约")
    return create_model(contract.get("format"), sensor, spec).restore(path)
