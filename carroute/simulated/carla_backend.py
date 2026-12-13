"""CARLA 与规划器坐标系换算（纯数值，无 carla 依赖，集中校准）。

规划器：右手系，x 东、y 北、z 上，yaw 弧度、CCW、0=东(+x)。
CARLA ：Unreal 左手系，X 前、Y 右、Z 上，rotation.yaw 度。

冒烟脚本 scripts/smoke_carla.py 会打印实测位置/航向，据此校准下列两个符号；
装好 CARLA 跑通冒烟后，若车辆转弯方向相反则翻转 CARLA_YAW_SIGN，
若锥桶左右镜像则翻转 CARLA_Y_SIGN。
"""
import math

# 实测校准（scripts/calibrate2.py）：
#   yaw=0 -> 车辆朝 +x（东）；steer=+1 -> 右转（yaw 顺时针增大、驶向 +y）。
#   即 CARLA 是 UE4 左手系：+Y=南、yaw 顺时针为正、steer 正=右转。
# 规划器是右手系：+y=北、yaw 逆时针为正、steer 正=左转。
# 故 Y 与 yaw 均需取反；steer 在 carla_env.step 里再取反（planner 左转 -> CARLA 左转）。
CARLA_Y_SIGN = -1.0     # planner.y -> CARLA.Y 的符号（北 -> 南，取反）
CARLA_YAW_SIGN = -1.0   # planner.yaw(rad->deg) 的符号（CCW -> CW，取反）


def world_to_carla(x, y, z=0.0):
    """(planner x, y, z) -> (CARLA x, y, z) 数值三元组。"""
    return (x, CARLA_Y_SIGN * y, z)


def yaw_to_carla_deg(yaw):
    """planner yaw(rad) -> CARLA rotation.yaw(deg)。"""
    return CARLA_YAW_SIGN * math.degrees(yaw)


def carla_to_world(x, y, z):
    """(CARLA x, y, z) -> (planner x, y, z)。"""
    return (x, CARLA_Y_SIGN * y, z)


def carla_yaw_to_world_rad(yaw_deg):
    """CARLA rotation.yaw(deg) -> planner yaw(rad)。"""
    return CARLA_YAW_SIGN * math.radians(yaw_deg)
