"""Continuous requests with a vehicle-specific, no-slip steering head."""

from dataclasses import asdict
import json
from typing import Protocol

import numpy as np
import torch
from torch import nn

from carroute.model.bev_cnn import BevEncoder
from carroute.simulated.four_wheel import FourWheelSteering, Twist


class SteeringPolicy(Protocol):
    def request(self, observation, previous): ...


class SteeringHead(nn.Module):
    """A convex combination of feasible twists stays inside every wheel half-plane.

    The two lock vertices represent the highest left/right curvature. Additional
    crab vertices allow coordinated lateral motion for four steerable wheels.
    """

    def __init__(self, car):
        super().__init__()
        vertices = [Twist(), car.lock(1), car.lock(-1)]
        for limit in (max(l.min_deg for l in car.limits), min(l.max_deg for l in car.limits)):
            if limit:
                vertices.append(car.check(Twist(0.0, float(np.tan(np.deg2rad(limit))))))
        self.register_buffer("vertices", torch.tensor(vertices, dtype=torch.float64))
        self.register_buffer("centres", torch.tensor(car.centres, dtype=torch.float64))
        self.register_buffer("scale", torch.tensor([max(1.0, -l.min_deg, l.max_deg) for l in car.limits]))
        self.register_buffer("active", torch.tensor([l.max_deg > 0 for l in car.limits]))

    def forward(self, logits):
        # Keep double precision up to the kinematic boundary. Rounding the four
        # angles independently can make a valid no-slip command incompatible.
        k, v = (logits.double().softmax(-1) @ self.vertices).split(1, dim=1)
        x, y = self.centres.T
        return torch.rad2deg(torch.atan2(v + x * k, 1 - y * k))


class SteeringCNN(nn.Module):
    architecture = "steering_cnn_gru_v1"
    title = "四轮请求角 · CNN + GRU"

    def __init__(self, cfg, spec):
        super().__init__()
        self.car = FourWheelSteering.from_config(cfg["vehicle"])
        self.contract = dict(
            format=self.architecture,
            vehicle=cfg["vehicle"],
            sensor=cfg["sensor"],
            sampling=asdict(spec),
            output="target_deg",
            wheels=["FL", "FR", "RL", "RR"],
        )
        sensor = cfg["sensor"]
        self.encoder = BevEncoder(h=sensor["bev_h"], w=sensor["bev_w"], out_dim=64)
        self.gru = nn.GRU(64 + 5, 64, batch_first=True)
        self.head = SteeringHead(self.car)
        self.policy = nn.Sequential(nn.Linear(68, 64), nn.ReLU(), nn.Linear(64, len(self.head.vertices)))

    def forward(self, bev, motion, previous):
        n, t = bev.shape[:2]
        if t != 4 or motion.shape != (n, t, 5) or previous.shape != (n, 4):
            raise ValueError("转向输入形状错误")
        emb = self.encoder(bev.float().flatten(0, 1)).reshape(n, t, 64)
        _, hidden = self.gru(torch.cat((emb, motion), dim=-1))
        logits = self.policy(torch.cat((hidden[-1], previous / self.head.scale), dim=-1))
        return self.head(logits)

    @torch.no_grad()
    def request(self, observation, previous):
        if observation.status != "ok" or not observation.aligned or len(observation.history) != 4:
            return None
        inputs = [
            torch.as_tensor(x, dtype=torch.float32)[None]
            for x in (observation.history, observation.motion, previous)
        ]
        angles = self(*inputs)[0].numpy()
        return self.car.from_angles(angles)

    def save(self, path):
        with open(path, "xb") as f:
            np.savez_compressed(
                f,
                contract=json.dumps(self.contract),
                **{
                    k: v.detach().cpu().numpy()
                    for k, v in self.state_dict().items()
                    if not k.startswith("head.")
                },
            )

    def restore(self, path):
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["contract"])) != self.contract:
                raise ValueError("车型或转向模型契约不匹配")
            state = {k: v for k, v in self.state_dict().items() if k.startswith("head.")}
            state.update(
                {
                    k: torch.from_numpy(data[k])
                    for k in data.files
                    if k != "contract" and not k.startswith("head.")
                }
            )
            self.load_state_dict(state)
        return self.eval()
