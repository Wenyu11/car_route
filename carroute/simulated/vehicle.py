"""车型参数注册表：运动学尺寸 + CARLA 蓝图。

不同车型差异：
  - 运动学：wheelbase（轴距）、max_steer_angle（最大前轮转角）、half_width（半宽）、max_accel
  - 尺寸：length（车长）、rear_axle_offset（原点至后轴距离），单位为米
  - CARLA：carla_blueprint（蓝图名）、spawn_z（出生高度）

The vehicle section can override a preset, or define all fields for a new type.
The generic route environments still honour historical env.* overrides.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class VehicleSpec:
    name: str
    wheelbase: float          # 轴距 (m)
    max_steer_angle: float    # 最大前轮转角 (rad)
    half_width: float         # 半宽 (m)，碰撞判定用
    length: float             # 车长 (m)
    max_accel: float          # 最大纵向加速度 (m/s^2)，运动学后端用
    carla_blueprint: str      # CARLA 蓝图名
    spawn_z: float = 0.3      # CARLA 出生高度 (m)
    rear_axle_offset: float = 0.0


VEHICLE_REGISTRY = {
    # 默认车型：与既有仿真/实车标定一致（wheelbase 2.5 / max_steer 0.6 / half_width 0.9）
    "model3": VehicleSpec(
        name="model3",
        wheelbase=2.5,
        max_steer_angle=0.6,
        half_width=0.9,
        length=4.7,
        max_accel=2.0,
        carla_blueprint="vehicle.tesla.model3",
        spawn_z=0.3,
    ),
    "audi_a2": VehicleSpec(
        name="audi_a2",
        wheelbase=2.6,
        max_steer_angle=0.65,
        half_width=0.9,
        length=4.8,
        max_accel=2.5,
        carla_blueprint="vehicle.audi.a2",
        spawn_z=0.3,
    ),
}


def get_vehicle(name):
    """按名取车型；未知名抛 KeyError 并列出可用车型。"""
    try:
        return VEHICLE_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"未注册车型 '{name}'，可用: {sorted(VEHICLE_REGISTRY)}"
        ) from None


def vehicle_from_config(config):
    """从 config 的 vehicle.type 取车型（默认 model3）。"""
    settings = dict(config.get("vehicle", {}))
    name = settings.pop("type", "model3")
    try:
        if name in VEHICLE_REGISTRY:
            vehicle = replace(get_vehicle(name), **settings)
        else:
            vehicle = VehicleSpec(name=name, **settings)
    except TypeError as exc:
        raise ValueError(f"Invalid vehicle profile {name!r}: {exc}") from exc
    dimensions = (vehicle.wheelbase, vehicle.half_width, vehicle.length, vehicle.max_steer_angle)
    if not all(value > 0 for value in dimensions):
        raise ValueError("Vehicle dimensions and max steering angle must be positive")
    return vehicle
