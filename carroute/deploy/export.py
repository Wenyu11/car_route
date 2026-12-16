"""Export a standalone steering bundle without reading a drive library."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import threading
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from carroute.data.trajectory import TrajectorySpec
from carroute.deploy import available
from carroute.deploy.contract import ARCH, ATOL_DEG, contract
from carroute.deploy.graph import export_graph
from carroute.deploy.runtime import OnnxSteering, digest
from carroute.model.steering import SteeringCNN

ROOT = Path(__file__).resolve().parents[2]
# Only known source files. Do not scan a workspace, model directory or build tree.
SDK_FILES = (
    "carroute/__init__.py",
    "carroute/deploy/__init__.py",
    "carroute/deploy/contract.py",
    "carroute/deploy/runtime.py",
    "carroute/deploy/replay.py",
    "carroute/common/geometry.py",
    "carroute/data/trajectory.py",
    "carroute/perception/cone_stream.py",
    "carroute/perception/bev.py",
    "carroute/simulated/four_wheel.py",
    "carroute/simulated/vehicle.py",
    "sdk/CMakeLists.txt",
    "sdk/include/carroute/steering.hpp",
    "sdk/src/steering.cpp",
    "sdk/src/window.cpp",
    "sdk/src/replay.cpp",
    "sdk/tests/stream.cpp",
    "sdk/README.md",
    "sdk/requirements.txt",
)
EXPORT_LOCK = threading.Lock()


def examples():
    """Fixed artificial DR tracks only. Include yaw wrap, translation and several invalid states."""
    rng = np.random.default_rng(71203)
    for ep, side in enumerate((1, -1)):
        t = 0
        for i in range(18):
            t += 100000
            yaw = side * (174 + i * 1.5)
            center = np.array([12 - i * 0.15, 9 + side * i * 0.015])
            # Deliberately keep coordinates away from a synthetic grid's cell centres.
            cones = np.array([[12 - j * 0.51, 9 + side * y] for j in range(17) for y in (-2.4, 2.4)])
            cones += rng.normal(0, 0.03, cones.shape)
            rng.shuffle(cones)
            row = dict(
                episode_id=ep,
                ts_us=t,
                pose_ts_us=t,
                rear_pose_dr=[*center, (yaw + 180) % 360 - 180],
                cones_dr=cones[2:].tolist(),
            )
            yield row
            if i == 5:
                yield row  # a duplicate must not change the next prediction
        for kind in ("gap", "empty", "unsynced", "outside"):
            t += 300000 if kind == "gap" else 100000
            invalid = dict(row, ts_us=t, pose_ts_us=t)
            if kind == "empty":
                invalid["cones_dr"] = []
            if kind == "unsynced":
                invalid["pose_ts_us"] -= 1
            if kind == "outside":
                invalid["cones_dr"] = [[900.0, 900.0]]
            yield invalid


@torch.inference_mode()
def validate(cfg, net, backend):
    stream = TrajectorySpec().stream(cfg["sensor"])
    previous = np.zeros(4, np.float32)
    expected = []
    errors = []
    for row in examples():
        obs = stream.push_dr(**row, heading_format="xy_deg")
        status = obs.status
        target = None
        if status == "ok" and len(obs.history) == 4:
            args = [torch.from_numpy(x[None]) for x in (obs.history, obs.motion, previous)]
            result = net(*args)[0].numpy()
            if not np.isfinite(result).all():
                raise ValueError("原模型输出无效")
            prediction = backend.angles(obs, previous)
            errors.append(np.abs(prediction - result))
            target = result.tolist()
            # Give both networks the same previous target. The SDK self-test
            # independently feeds back its own predictions against this trace.
            previous = result.astype(np.float32)
        elif status != "late":
            previous.fill(0.0)
            if status == "ok":
                status = "warming_up"
        expected.append(dict(frame=row, status=status, target_deg=target))
    if not errors or np.max(errors) > ATOL_DEG:
        raise ValueError("ONNX 数值校验未通过，取消导出")
    return expected, dict(
        frames=len(expected),
        predictions=len(errors),
        max_error_deg=np.max(errors, axis=0).tolist(),
        atol_deg=ATOL_DEG,
    )


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()


def package(weights, *, cfg=None, expected_sha=None, only_model=False):
    if not available():
        raise ValueError("请安装 requirements-deploy.txt 后重启工作台")
    if not EXPORT_LOCK.acquire(blocking=False):
        raise ValueError("已有 ONNX 导出正在进行")
    try:
        return _package(weights, cfg, expected_sha, only_model)
    finally:
        EXPORT_LOCK.release()


def _package(weights, cfg, expected_sha, only_model):
    import onnx
    import onnxruntime as ort
    from carroute.deploy.runtime import ConeReplay

    raw = Path(weights).read_bytes()
    if expected_sha and digest(raw) != expected_sha:
        raise ValueError("登记权重与文件摘要不符")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        info = json.loads(str(data["contract"]))
    if info["format"] != ARCH:
        raise ValueError("仅直接转向模型可导出四轮角，轨迹与 PPO 仍需规划控制器")
    if cfg is None:
        cfg = {k: info[k] for k in ("vehicle", "sensor")}
    spec = contract(cfg)
    # Do not perturb the training RNG by instantiating the inference copy.
    with torch.random.fork_rng(devices=[]):
        net = SteeringCNN(cfg, TrajectorySpec()).restore(BytesIO(raw))
        model = export_graph(net)
    backend = OnnxSteering(cfg, model)
    replay, metrics = validate(cfg, net, backend)
    stream = ConeReplay(backend)
    for record in replay:
        output = stream.push(**record["frame"])
        if output["status"] != record["status"] or (
            output["valid"]
            and np.max(np.abs(np.asarray(output["target_deg"]) - record["target_deg"])) > ATOL_DEG
        ):
            raise ValueError("历史请求回放校验失败")
    if only_model:
        return model
    manifest = dict(
        contract=spec,
        source_sha256=digest(raw),
        onnx_sha256=digest(model),
        validation=metrics,
        versions=dict(torch=str(torch.__version__), onnx=onnx.__version__, onnxruntime=ort.__version__),
        backend="CPUExecutionProvider",
        usage="offline_validation",
    )
    out = BytesIO()
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("steering.onnx", model)
        archive.writestr("manifest.json", encode(manifest))
        archive.writestr("replay.json", encode(replay))
        for file in SDK_FILES:
            archive.write(ROOT / file, file)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New .zip bundle or bare .onnx file")
    args = parser.parse_args()
    if args.out.suffix not in (".zip", ".onnx") or args.out.exists():
        parser.error("Choose a new .zip or .onnx path")
    torch.set_num_threads(1)
    data = package(args.weights, only_model=args.out.suffix == ".onnx")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as file:
        file.write(data)
    print(args.out, digest(data))


if __name__ == "__main__":
    main()
