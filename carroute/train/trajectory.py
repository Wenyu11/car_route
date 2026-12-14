"""Offline DR trajectory regression. No steering or CAN fields are needed."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from carroute.data.trajectory import examples
from carroute.model.trajectory import RearTrajectory


class Windows(Dataset):
    """Keep binary occupancy compact; only unpack examples in the current batch."""
    def __init__(self, rows, sensor, spec):
        self.items = []
        self.drives = set()
        self.width = sensor["bev_w"]

        def read():
            for row in rows:
                self.drives.add(row["episode_id"])
                yield row

        for item in examples(read(), sensor, spec):
            self.items.append((np.packbits(item.bev_history, axis=-1), item.motion, item.future_xy))
        if not self.items:
            raise ValueError("No complete windows. Check timestamps, recording length and valid DR poses.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        packed, motion, target = self.items[index]
        return np.unpackbits(packed, axis=-1, count=self.width), motion, target


@torch.no_grad()
def evaluate(model, batches):
    """Window-weighted average displacement error and final point error in metres."""
    device = model.times.device
    model.eval()
    errors = {"network": [], "straight": []}
    for bev, motion, target in batches:
        motion, target = motion.to(device), target.to(device)
        pred = model(bev.to(device), motion)
        for name, xy in (("network", pred), ("straight", model.straight(motion))):
            errors[name].append(torch.linalg.vector_norm(xy - target, dim=2).cpu())
    metrics = {}
    for name, parts in errors.items():
        err = torch.cat(parts)
        metrics[name] = {"ade_m": float(err.mean()), "fde_m": float(err[:, -1].mean())}
    return metrics


def fit(train_rows, validation_rows, sensor, spec, *, epochs=8, batch_size=64, seed=321,
        device="cpu", on_epoch=None):
    """Caller splits by complete drives. Do not mix mirrored copies between splits."""
    if epochs < 1:
        raise ValueError("Expected at least one epoch")
    train = Windows(train_rows, sensor, spec)
    valid = Windows(validation_rows, sensor, spec)
    if train.drives & valid.drives:
        raise ValueError("Training and validation must use disjoint drive IDs")
    torch.manual_seed(seed)
    model = RearTrajectory(sensor, spec).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    batches = DataLoader(train, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        model.train()
        total = 0.
        for bev, motion, target in batches:
            pred = model(bev.to(device), motion.to(device))
            loss = F.smooth_l1_loss(pred, target.to(device), beta=.1)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite trajectory loss")
            total += loss.item() * len(target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if on_epoch is not None:
            on_epoch(epoch + 1, total / len(train))
    metrics = evaluate(model, DataLoader(valid, batch_size=batch_size))
    metrics.update(train_windows=len(train), validation_windows=len(valid),
                   train_drives=len(train.drives), validation_drives=len(valid.drives))
    return model, metrics
