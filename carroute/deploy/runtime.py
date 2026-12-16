"""ONNX Runtime inference with the same DR stream and previous-request semantics as the SDK."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from carroute.data.trajectory import TrajectorySpec
from carroute.deploy.contract import INPUTS, OUTPUTS, ARCH, ATOL_DEG, contract
from carroute.simulated.four_wheel import FourWheelSteering, Twist

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def decode_for_simulator(car, angles):
    """Reconstruct a single feasible twist within FP32 rounding error only."""
    a = np.asarray(angles, dtype=np.float64)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError("无效轮角输出")
    lo = np.array([lim.min_deg for lim in car.limits])
    hi = np.array([lim.max_deg for lim in car.limits])
    if np.any(a < lo - ATOL_DEG) or np.any(a > hi + ATOL_DEG):
        raise ValueError("请求角超过车型限值")
    x, y = np.asarray(car.centres).T
    t = np.tan(np.deg2rad(a))
    col = x + t * y
    if hi[2] == 0:
        k, v = float(col @ t / (col @ col)), 0.0
    else:
        k, v = np.linalg.lstsq(np.column_stack([col, np.ones(4)]), t, rcond=None)[0]
    if np.any(1 - y * k <= 0):
        raise ValueError("无效运动状态")
    # At a steering limit, contract the common twist instead of clipping
    # individual wheels. Reject any correction larger than numerical noise.
    scale = 1.0
    for xx, yy, low, high in zip(x, y, lo, hi):
        for sign, angle in ((1, high), (-1, low)):
            b = math.tan(math.radians(angle))
            lhs = sign * ((xx + b * yy) * k + v)
            if lhs > sign * b:
                scale = min(scale, sign * b / lhs)
    state = car.check(Twist(float(k * scale), float(v * scale)))
    if np.max(np.abs(np.asarray(car.angles(state)) - a)) > ATOL_DEG:
        raise ValueError("四轮角与无侧滑几何不一致")
    return state


class OnnxSteering:
    architecture = ARCH

    def __init__(self, cfg, raw, provider="cpu"):
        import onnxruntime as ort

        self.car = FourWheelSteering.from_config(cfg["vehicle"])
        self.sensor = cfg["sensor"]
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        if provider not in PROVIDERS:
            raise ValueError("未知 ONNX Runtime 推理后端")
        chain = PROVIDERS[provider]
        if not set(chain).issubset(ort.get_available_providers()):
            raise ValueError(f"当前 ONNX Runtime 缺少所需后端 {chain}")
        self.session = ort.InferenceSession(raw, opt, providers=chain)
        self.session.disable_fallback()
        if self.session.get_providers() != chain:
            raise RuntimeError("推理后端初始化失败或发生降级")
        data = self.session.get_modelmeta().custom_metadata_map
        if json.loads(data.get("carroute.contract", "null")) != contract(cfg):
            raise ValueError("ONNX 内嵌配置与车型或传感器不匹配")
        for nodes, expected in ((self.session.get_inputs(), INPUTS), (self.session.get_outputs(), OUTPUTS)):
            if {x.name: x.shape for x in nodes} != expected or any(x.type != "tensor(float)" for x in nodes):
                raise ValueError("ONNX 输入输出名称、形状或精度不匹配")

    @classmethod
    def open(cls, directory, *, provider="cpu", expected_cfg=None):
        folder = Path(directory)
        meta = json.loads((folder / "manifest.json").read_bytes())
        raw = (folder / "steering.onnx").read_bytes()
        cfg = meta["contract"]
        if meta["onnx_sha256"] != digest(raw) or cfg != contract(expected_cfg or cfg):
            raise ValueError("部署包与车型、输入契约或文件摘要不一致")
        return cls(cfg, raw, provider)

    def _infer(self, obs, previous):
        if obs.status != "ok" or not obs.aligned or len(obs.history) != 4:
            return None, None
        feed = dict(
            bev_history=obs.history[None],
            motion=obs.motion[None],
            previous_target_deg=np.asarray(previous, np.float32)[None],
        )
        if not all(np.isfinite(x).all() for x in feed.values()):
            raise ValueError("推理输入非有限")
        angles = self.session.run(["target_deg"], feed)[0][0]
        return angles, decode_for_simulator(self.car, angles)

    def angles(self, obs, previous):
        return self._infer(obs, previous)[0]

    def request(self, obs, previous):
        return self._infer(obs, previous)[1]


class ConeReplay:
    """One state per ordered drive. No stale request is returned on a fault."""

    def __init__(self, model):
        self.model = model
        self.stream = TrajectorySpec().stream(model.sensor)
        self.reset()

    def reset(self):
        self.stream.reset()
        self.previous = np.zeros(4, np.float32)

    def push(self, *, episode_id, ts_us, rear_pose_dr, cones_dr, pose_ts_us=None):
        result = dict(episode_id=episode_id, ts_us=ts_us, valid=False, target_deg=None)
        obs = self.stream.push_dr(
            episode_id,
            ts_us,
            rear_pose_dr=rear_pose_dr,
            cones_dr=cones_dr,
            heading_format="xy_deg",
            pose_ts_us=pose_ts_us,
        )
        if obs.status == "late":
            return dict(result, status="late")
        if obs.status != "ok" or len(obs.history) < 4:
            self.previous.fill(0.0)
            return dict(result, status="warming_up" if obs.status == "ok" else obs.status)
        try:
            values = self.model.angles(obs, self.previous)
        except Exception:
            self.reset()
            raise
        self.previous = values.copy()
        return dict(result, status="ok", valid=True, target_deg=values.tolist())
