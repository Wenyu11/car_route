"""Steering network and compatibility exports for square v1."""
import torch
from torch import nn

from carroute.perception.cone_fitting import corner_pose, features

HIDDEN = (64, 64)


def validate_hidden(hidden):
    if not isinstance(hidden, (list, tuple)) or not hidden or not all(
        type(n) is int and 1 <= n <= 4096 for n in hidden
    ):
        raise ValueError("square.hidden must contain positive layer widths up to 4096")
    return tuple(hidden)


class SquareActor(nn.Sequential):
    """Keep the original numeric layer names for SB3 and NPZ compatibility."""
    action_dim = 1

    def __init__(self, hidden=HIDDEN):
        widths = validate_hidden(hidden)
        layers = []
        previous = 3
        for width in widths:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        super().__init__(*layers, nn.Linear(previous, 1))
        self.hidden = widths

    @classmethod
    def from_config(cls, config):
        return cls(config.get("square", {}).get("hidden", HIDDEN))

    @torch.no_grad()
    def predict(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self[0].weight.device)
        return self(x.reshape(-1, 3)).clamp(-1, 1).cpu().numpy()


actor = SquareActor


def save_actor(net, path):
    from carroute.model.checkpoint import save_actor
    return save_actor(net, path)


def load_actor(path):
    from carroute.model.checkpoint import load_actor
    return load_actor(path)


@torch.no_grad()
def predict(net, left, right):
    pose, sign = corner_pose(left, right)
    return sign * net(torch.from_numpy(features(pose))).clamp(-1, 1).item()
