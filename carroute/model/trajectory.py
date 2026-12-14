"""Trajectory prediction in metres. This module has no actuator outputs."""
from abc import ABC, abstractmethod
import json
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from carroute.model.bev_cnn import BevEncoder


class TrajectoryModel(nn.Module, ABC):
    """Shared V1 contract. Subclasses supply a versioned ID and a batched forecast."""
    architecture: str
    title: str

    def __init__(self, sensor, spec):
        super().__init__()
        self.window = spec.window
        self.contract = dict(format=self.architecture, sampling=asdict(spec),
                             sensor={key: sensor[key] for key in
                                     ("bev_h", "bev_w", "x_min", "x_max", "y_min", "y_max")})
        self.register_buffer("times", torch.as_tensor(spec.offsets * 1e-6, dtype=torch.float32))

    @abstractmethod
    def forecast(self, bev_history: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        """Return [batch, steps, 2] rear-axle positions in the current ego frame, metres."""

    def straight(self, motion):
        # Historical longitudinal velocity only, using actual elapsed time.
        speed = motion[:, 0, 0] / motion[:, 0, 4]
        x = speed[:, None] * self.times
        return torch.stack((x, torch.zeros_like(x)), dim=-1)

    def forward(self, bev_history, motion):
        sensor = self.contract["sensor"]
        if (bev_history.ndim != 5 or bev_history.shape[1:] !=
                (self.window, 1, sensor["bev_h"], sensor["bev_w"])
                or motion.shape != (len(bev_history), self.window, 5)
                or motion.dtype != torch.float32 or not torch.isfinite(motion).all()):
            raise ValueError("Expected complete, aligned cone and DR histories")
        result = self.forecast(bev_history.float(), motion)
        if (not isinstance(result, torch.Tensor) or result.shape != (len(motion), len(self.times), 2)
                or result.dtype != torch.float32 or result.device != motion.device
                or not torch.isfinite(result).all()):
            raise ValueError("Forecast must be finite float32 [batch, steps, 2] on the input device")
        return result

    @torch.no_grad()
    def predict(self, observation):
        """One full window from ConeStream.push_dr, or None while warming up."""
        if (observation.status != "ok" or not observation.aligned
                or len(observation.history) != self.window):
            return None
        bev = torch.as_tensor(observation.history, device=self.times.device)
        motion = torch.as_tensor(observation.motion, device=self.times.device)
        return self(bev[None], motion[None])[0].cpu().numpy()

    def save(self, path):
        with open(path, "xb") as f:
            np.savez_compressed(f, contract=json.dumps(self.contract),
                                **{k: v.detach().cpu().numpy() for k, v in self.state_dict().items()})

    def restore(self, path):
        with np.load(path, allow_pickle=False) as data:
            if "contract" not in data or json.loads(str(data["contract"])) != self.contract:
                raise ValueError("Incompatible architecture, trajectory sampling or sensor geometry")
            if not np.array_equal(data["times"], self.times.cpu().numpy()):
                raise ValueError("Forecast horizon differs from checkpoint")
            self.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files if k != "contract"})
        return self.eval()


class RearTrajectory(TrajectoryModel):
    architecture = "rear_xy_v1"
    title = "BEV CNN + GRU"

    def __init__(self, sensor, spec):
        super().__init__(sensor, spec)
        self.encoder = BevEncoder(h=sensor["bev_h"], w=sensor["bev_w"], out_dim=64)
        self.gru = nn.GRU(64 + 5, 64, batch_first=True)
        self.residual = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, spec.steps * 2))

    def forecast(self, bev_history, motion):
        context = self.encoder(bev_history.flatten(0, 1)).reshape(len(motion), self.window, -1)
        _, hidden = self.gru(torch.cat([context, motion], dim=-1))
        correction = self.residual(hidden[-1]).reshape(len(motion), len(self.times), 2)
        return self.straight(motion) + correction * self.times[None, :, None]
