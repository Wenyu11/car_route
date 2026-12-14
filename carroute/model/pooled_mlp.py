"""Small second architecture for exercising the complete trajectory contract."""
import torch
from torch import nn

from carroute.model.trajectory import TrajectoryModel


class PooledMLP(TrajectoryModel):
    architecture = "pooled_mlp_v1"
    title = "BEV 池化 + MLP"

    def __init__(self, sensor, spec):
        super().__init__(sensor, spec)
        self.pool = nn.AdaptiveMaxPool2d((12, 12))
        self.head = nn.Sequential(nn.Linear(spec.window * (12*12 + 5), 96),
                                  nn.ReLU(), nn.Linear(96, spec.steps*2))

    def forecast(self, bev_history, motion):
        context = self.pool(bev_history.flatten(0, 1)).reshape(len(motion), self.window, -1)
        features = torch.cat((context, motion), dim=-1).flatten(1)
        correction = self.head(features).reshape(len(motion), len(self.times), 2)
        return self.straight(motion) + correction * self.times[None, :, None]
