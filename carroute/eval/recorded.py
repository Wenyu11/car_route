"""Open-loop error on a single synchronized drive. Only return predictions, never modify raw frames."""
from itertools import islice

import numpy as np
import torch

from carroute.data.trajectory import TrajectorySpec, examples
from carroute.model.registry import load_model


@torch.inference_mode()
def predict_drive(cfg, weights, frames):
    spec = TrajectorySpec()
    model = load_model(weights, cfg["sensor"], spec)
    stream = examples(frames, cfg["sensor"], spec)
    paths = {}
    errors = []
    while batch := list(islice(stream, 32)):
        bev = torch.from_numpy(np.stack([x.bev_history for x in batch]))
        motion = torch.from_numpy(np.stack([x.motion for x in batch]))
        target = np.stack([x.future_xy for x in batch])
        predicted = model(bev, motion).numpy()
        if not np.isfinite(predicted).all():
            raise ValueError("预测结果异常，请核对坐标量纲和时间戳")
        errors.append(np.linalg.norm(predicted-target, axis=2))
        paths.update({str(item.ts_us): path.tolist() for item, path in zip(batch, predicted)})
    if not errors:
        raise ValueError("行程没有完整的历史和未来窗口")
    err = np.concatenate(errors)
    return dict(paths=paths, windows=len(err), ade_m=float(err.mean()), fde_m=float(err[:, -1].mean()),
                rmse_m=float(np.sqrt(np.mean(err**2))))
