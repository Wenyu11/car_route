"""行为克隆（BC）训练：用 MSE 回归专家动作 [steer, throttle]。

支持 model.arch 切换（bev_cnn / mlp / gru），每 epoch 记录 train/val loss 到 CSV。
"""
import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader, TensorDataset

from carroute.common.config import load_config
from carroute.data.dataset import load_torch_tensors
from carroute.model.registry import build_bev_model
from carroute.train.base import Trainer


def load_dataset(path):
    return load_torch_tensors(path)


class BCTrainer(Trainer):
    name = "bc"

    def __init__(self, config):
        super().__init__(config)
        arch = config.get("model", {}).get("arch", "bev_cnn")
        self.model = build_bev_model(arch, config)

    def train(self, dataset_path, checkpoint_path):
        cfg = self.config["bc"]
        bev, state, action = load_dataset(dataset_path)

        n = len(bev)
        n_val = max(1, int(n * cfg.get("val_split", 0.1)))
        ds = TensorDataset(bev, state, action)
        train_ds, val_ds = torch.utils.data.random_split(ds, [n - n_val, n_val])
        train_dl = DataLoader(train_ds, batch_size=cfg.get("batch_size", 128), shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=cfg.get("batch_size", 128))

        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.get("lr", 1e-3))
        loss_fn = torch.nn.MSELoss()
        epochs = cfg.get("epochs", 50)

        log_path = cfg.get("log_path", "artifacts/bc_train_log.csv")
        log_dir = os.path.dirname(os.path.abspath(log_path))
        os.makedirs(log_dir, exist_ok=True)
        fh = open(log_path, "w", newline="")
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss", "val_loss"])

        for ep in range(epochs):
            self.model.train()
            tot = 0.0
            for b, s, a in train_dl:
                opt.zero_grad()
                out = self.model({"bev": b, "state": s})
                loss = loss_fn(out, a)
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            self.model.eval()
            val = 0.0
            with torch.no_grad():
                for b, s, a in val_dl:
                    val += loss_fn(self.model({"bev": b, "state": s}), a).item() * len(b)
            train_loss = tot / len(train_ds)
            val_loss = val / len(val_ds)
            w.writerow([ep + 1, train_loss, val_loss])
            if ep == 0 or (ep + 1) % 10 == 0:
                print(
                    f"epoch {ep+1}/{epochs} "
                    f"train_loss={train_loss:.5f} val_loss={val_loss:.5f}"
                )
        fh.close()

        self.save(checkpoint_path)
        return self.model

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"saved BC checkpoint -> {path}")


def train(config, dataset_path, checkpoint_path):
    return BCTrainer(config).train(dataset_path, checkpoint_path)


def main(argv=None):
    p = argparse.ArgumentParser(description="BC 训练")
    p.add_argument("--config", default="configs/bc.yaml")
    p.add_argument("--dataset", default=None)
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args(argv)
    config = load_config(args.config)
    dataset = args.dataset or config["bc"].get("demos_path", "artifacts/demos.npz")
    checkpoint = args.checkpoint or config["bc"].get("checkpoint", "artifacts/bc.pt")
    train(config, dataset, checkpoint)


if __name__ == "__main__":
    main()
