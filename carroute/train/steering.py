"""Synchronized expert commands for simulated drives. Never infer targets from real DR."""

import numpy as np
from torch.utils.data import Dataset
import torch
from torch.nn import functional as F

from carroute.data.trajectory import TrajectorySpec
from carroute.scenarios.four_wheel import demonstration
from carroute.scenarios.registry import resolve
from carroute.simulated.four_wheel import FourWheelSteering, WHEELS


def source(key):
    name, _, side = key.partition("@")
    if not name.startswith("sim/"):
        raise ValueError("实车数据缺少同期专家请求，不能监督转向训练")
    return int(name.split("/")[1]), {"left": 1, "right": -1, "": None}[side]


def labelled(cfg, key, scale=1.0):
    seed, direction = source(key)
    car = FourWheelSteering.from_config(cfg["vehicle"])
    labels = []
    previous = [0.0] * 4

    def capture(before, target, pose, gap):
        nonlocal previous
        request = list(car.angles(target))
        labels.append(
            dict(
                previous_target_deg=previous,
                expert_target_deg=request,
                wheel_deg=list(car.angles(before)),
                source=key,
            )
        )
        previous = request

    rows = list(
        demonstration(
            cfg, seed, replay_side=direction, observe=resolve(cfg).observe, scale=scale, trace=capture
        )
    )
    return rows, labels


class SteeringWindows(Dataset):
    def __init__(self, cfg, drives, keys, augment=False):
        self.items = []
        self.groups = []
        self.width = cfg["sensor"]["bev_w"]
        self.labels = []
        spec = TrajectorySpec()
        for i, key in enumerate(keys):
            rows, labels = labelled(cfg, key)
            if rows != drives[key]:
                raise ValueError("当前行程与专家配置不符，拒绝错位转向标签")
            self.add(cfg, spec, key, rows, labels)
            if augment:
                # Only include milder steering when that entire alternative
                # demonstration passes the same swept-body and exit checks.
                for factor in (0.85, 0.93, 0.975):
                    try:
                        rows, labels = labelled(cfg, key, factor)
                    except ValueError:
                        continue
                    self.add(cfg, spec, key + "#" + str(factor), rows, labels)
                    break
        if not self.items:
            raise ValueError("缺少有效的转向监督窗口")

    def add(self, cfg, spec, key, rows, labels):
        stream = spec.stream(cfg["sensor"])
        start = len(self.items)
        for row, label in zip(rows, labels):
            obs = stream.push_dr(**row, heading_format=spec.heading_format)
            if obs.status != "ok" or len(obs.history) != spec.window:
                continue
            self.items.append(
                (
                    np.packbits(obs.history.astype(np.uint8), axis=-1),
                    obs.motion,
                    np.float32(label["previous_target_deg"]),
                    np.float32(label["expert_target_deg"]),
                )
            )
            self.labels.append(dict(label, source=key, ts_us=row["ts_us"], episode_id=row["episode_id"]))
        if len(self.items) > start:
            self.groups.append((start, len(self.items)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        bev, *other = self.items[i]
        return (np.unpackbits(bev, axis=-1, count=self.width), *other)


def loss(net, pred, actual, previous, change_weight=0.1):
    active = net.head.active
    scale = net.head.scale[active]
    p, y, last = (x[:, active] / scale for x in (pred, actual, previous))
    # Penalize the magnitude of incorrect changes at onset and release.
    return F.smooth_l1_loss(p, y, beta=0.1) + change_weight * F.smooth_l1_loss(
        (p - last).abs(), (y - last).abs(), beta=0.1
    )


def angle_metrics(pred, target, active):
    err = np.abs(pred[:, active] - target[:, active])
    return dict(
        mae_deg=float(err.mean()),
        rmse_deg=float(np.sqrt((err**2).mean())),
        max_deg=float(err.max()),
        wheel_mae=dict(zip(WHEELS, np.abs(pred - target).mean(axis=0).tolist())),
    )


@torch.inference_mode()
def validate(net, data):
    """Autoregressive replay. Previous requests are the policy's own, never expert forcing."""
    net.eval()
    p, y, prev = [], [], []
    for start, end in data.groups:
        last = torch.zeros(1, 4)
        for i in range(start, end):
            bev, motion, _, target = data[i]
            prev.append(last[0])
            last = net(torch.from_numpy(bev)[None], torch.from_numpy(motion)[None], last).float()
            p.append(last[0])
            y.append(target)
    pred = torch.stack(p)
    target = torch.from_numpy(np.stack(y))
    return dict(
        loss=float(loss(net, pred, target, torch.stack(prev))),
        steering=angle_metrics(pred.numpy(), target.numpy(), net.head.active.numpy()),
    )
