"""训练方法注册表：名字 → Trainer 类；build_trainer 构建实例。"""
from carroute.train.bc import BCTrainer
from carroute.train.dagger import DAggerTrainer
from carroute.train.rl import RLTrainer
from carroute.train.square import SquareTrainer

TRAIN_REGISTRY = {
    "square": SquareTrainer,
    "bc": BCTrainer,
    "rl": RLTrainer,
    "dagger": DAggerTrainer,
}


def build_trainer(name, config, **kwargs):
    if name not in TRAIN_REGISTRY:
        raise KeyError(
            f"未知训练方法 '{name}'（可选: {sorted(TRAIN_REGISTRY)}）"
        )
    return TRAIN_REGISTRY[name](config, **kwargs)


def available_trainers():
    return sorted(TRAIN_REGISTRY)
