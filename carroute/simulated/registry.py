"""环境后端注册表 + 工厂。

backend 名 → 构建函数。carla 后端延迟导入，避免无 CARLA 时 import 失败。
"""


def _kinematic(config, seed):
    from carroute.simulated.kinematic_env import KinematicEnv

    return KinematicEnv(config, seed=seed)


def _carla(config, seed):
    from carroute.simulated.carla_env import CarRouteEnv

    server = config.get("carla", {})
    return CarRouteEnv(config, seed=seed, host=server.get("host", "127.0.0.1"),
                       port=server.get("port", 2000), town=server.get("town", "Town04"))


def _square(config, seed):
    from carroute.simulated.square import SquareEnv

    return SquareEnv(config, seed=seed)


BACKEND_REGISTRY = {
    "square": _square,
    "kinematic": _kinematic,
    "carla": _carla,
}


def build_env(config, backend="kinematic", seed=None):
    """按后端名构建 gym.Env；未知后端抛 KeyError 并列出可用后端。"""
    try:
        factory = BACKEND_REGISTRY[backend]
    except KeyError:
        raise KeyError(
            f"未注册后端 '{backend}'，可用: {sorted(BACKEND_REGISTRY)}"
        ) from None
    return factory(config, seed)
