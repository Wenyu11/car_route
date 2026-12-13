"""模型架构注册表：名字 → 策略类；build_model 按全量配置构建。"""
from carroute.model.bev_cnn import BevCnnPolicy
from carroute.model.gru import GruPolicy
from carroute.model.mlp import MLPPolicy
from carroute.model.square import SquareActor

MODEL_REGISTRY = {
    "square": SquareActor,
    "bev_cnn": BevCnnPolicy,
    "mlp": MLPPolicy,
    "gru": GruPolicy,
}


def build_model(name, config):
    """按 arch 名字从全量配置构建策略实例。"""
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"未知模型架构 '{name}'（可选: {sorted(MODEL_REGISTRY)}）"
        )
    return MODEL_REGISTRY[name].from_config(config)


def build_bev_model(name, config):
    if name == "square":
        raise ValueError("Use train-square / eval-square for the 3-feature steering model")
    return build_model(name, config)


def available_models():
    return sorted(MODEL_REGISTRY)
