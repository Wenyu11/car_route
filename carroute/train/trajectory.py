"""Offline DR trajectory regression. No steering or CAN fields are needed."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from carroute.data.trajectory import examples
from carroute.model.registry import DEFAULT_MODEL, create_model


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


def objective_loss(pred, target, objective):
    # 三个分组使用同一损失定义。按坐标求均值，和按欧氏距离统计的 ADE 分开。
    return (F.smooth_l1_loss(pred, target, beta=.1) if objective == "smooth_l1"
            else F.mse_loss(pred, target))


@torch.no_grad()
def evaluate(model, batches, objective="smooth_l1"):
    """Window-weighted average displacement error and final point error in metres."""
    device = model.times.device
    model.eval()
    errors = {"network": [], "straight": []}
    total = 0.
    for bev, motion, target in batches:
        motion, target = motion.to(device), target.to(device)
        pred = model(bev.to(device), motion)
        total += objective_loss(pred, target, objective).item() * len(target)
        for name, xy in (("network", pred), ("straight", model.straight(motion))):
            errors[name].append(torch.linalg.vector_norm(xy - target, dim=2).cpu())
    metrics = {}
    for name, parts in errors.items():
        err = torch.cat(parts)
        # RMSE 是二维欧氏距离的均方根，单位为米。MSE 训练损失会对 x/y 两个坐标取均值。
        metrics[name] = {"ade_m": float(err.mean()), "fde_m": float(err[:, -1].mean()),
                         "rmse_m": float(err.square().mean().sqrt()),
                         "by_step_m": err.mean(dim=0).tolist()}
    metrics["loss"] = total / len(batches.dataset)
    return metrics


def fit(train_rows, validation_rows, sensor, spec, *, epochs=8, batch_size=64, seed=321,
        device="cpu", on_epoch=None, learning_rate=.001, optimizer_name="Adam",
        objective="smooth_l1", initialize=None, architecture=DEFAULT_MODEL,
        holdout_rows=None, on_metrics=None, corrections=()):
    """Caller splits by complete drives. Do not mix mirrored copies between splits."""
    optimizers = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
    if (epochs < 1 or batch_size < 1 or not 0 < learning_rate < np.inf
            or objective not in ("smooth_l1", "mse") or optimizer_name not in optimizers):
        raise ValueError("Invalid trajectory training options")
    train = Windows(train_rows, sensor, spec)
    valid = Windows(validation_rows, sensor, spec)
    if train.drives & valid.drives:
        raise ValueError("Training and validation must use disjoint drive IDs")
    torch.manual_seed(seed)
    model = create_model(architecture, sensor, spec).to(device)
    if initialize is not None:
        model.restore(initialize)
    optimizer = optimizers[optimizer_name](model.parameters(), lr=learning_rate)
    aggregate = torch.utils.data.ConcatDataset([train, corrections]) if corrections else train
    batches = DataLoader(aggregate, batch_size=batch_size, shuffle=True)
    # 即使 shuffle=False，DataLoader 迭代也会抽取随机数。单独的生成器避免改变下轮训练顺序。
    validation = DataLoader(valid, batch_size=batch_size, generator=torch.Generator())
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for bev, motion, target in batches:
            pred = model(bev.to(device), motion.to(device))
            target = target.to(device)
            loss = objective_loss(pred, target, objective)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite trajectory loss")
            total += loss.item() * len(target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        metrics = evaluate(model, validation, objective)
        history.append(dict(epoch=epoch+1, train_loss=total/len(aggregate), validation_loss=metrics["loss"],
                            ade_m=metrics["network"]["ade_m"], fde_m=metrics["network"]["fde_m"],
                            rmse_m=metrics["network"]["rmse_m"]))
        if on_metrics is not None:
            on_metrics(history[-1])
        if on_epoch is not None:
            on_epoch(epoch + 1, total / len(aggregate))
    # 只评估最终权重。测试集不参与梯度更新、选轮或学习率调整。
    metrics.update(history=history, test_drives=0, test_windows=0,
                   horizon_s=(spec.offsets * 1e-6).tolist())
    if holdout_rows is not None:
        holdout = Windows(holdout_rows, sensor, spec)
        if holdout.drives & (train.drives | valid.drives):
            raise ValueError("Test drives must be independent")
        metrics.update(test=evaluate(model, DataLoader(holdout, batch_size=batch_size), objective),
                       test_drives=len(holdout.drives), test_windows=len(holdout))
    metrics.update(train_windows=len(aggregate), validation_windows=len(valid),
                   train_drives=len(train.drives), validation_drives=len(valid.drives))
    return model, metrics
