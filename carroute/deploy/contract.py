"""Portable contract shared by exporters and the torch-free Python SDK."""

from dataclasses import asdict

from carroute.data.trajectory import TrajectorySpec
from carroute.simulated.four_wheel import WHEELS
from carroute.deploy import FORMAT

ARCH = "steering_cnn_gru_v1"
INPUTS = {"bev_history": [1, 4, 1, 96, 96], "motion": [1, 4, 5], "previous_target_deg": [1, 4]}
OUTPUTS = {"target_deg": [1, 4]}
OPSET = 17
ATOL_DEG = 1e-4


def contract(cfg):
    sensor = cfg["sensor"]
    if sensor["bev_h"] != 96 or sensor["bev_w"] != 96:
        raise ValueError("当前 SDK 要求 96×96 栅格")
    return dict(
        format=FORMAT,
        architecture=ARCH,
        wheels=list(WHEELS),
        angle_unit="degree",
        positive="left",
        sensor=sensor,
        vehicle=cfg["vehicle"],
        inputs=INPUTS,
        outputs=OUTPUTS,
        opset=OPSET,
        sampling=asdict(TrajectorySpec()),
        dtype="float32",
        motion=["dx_m", "dy_m", "sin_delta_yaw", "cos_delta_yaw", "dt_s"],
        order="oldest_to_newest",
    )
