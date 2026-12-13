"""训练方法注册表 + DAgger 冒烟测试。"""
import os
import tempfile

import numpy as np

from carroute.common.config import load_config
from carroute.model.base import BasePolicy
from carroute.train.dagger import DAggerTrainer
from carroute.train.registry import available_trainers, build_trainer


def test_success_rate_counts_completed_episodes():
    from carroute.train.callbacks import TrainLogCallback

    cb = TrainLogCallback("unused")
    cb.locals = dict(dones=[False, True, True], infos=[
        {"success": False}, {"success": True}, {"success": False},
    ])
    assert cb._on_step()
    assert (cb._succ, cb._eps) == (1, 2)


def test_registry_has_supported_trainers():
    assert set(available_trainers()) == {"bc", "rl", "dagger", "square"}


def test_build_trainer_returns_instances():
    cfg = load_config("configs/scenario.yaml")
    assert build_trainer("bc", cfg).name == "bc"
    assert build_trainer("rl", cfg).name == "rl"
    assert build_trainer("dagger", cfg).name == "dagger"


def test_dagger_smoke():
    tmpdir = tempfile.mkdtemp()
    expert = os.path.join(tmpdir, "expert.npz")
    n = 16
    np.savez_compressed(
        expert,
        bev=np.zeros((n, 1, 96, 96), dtype=np.float32),
        state=np.zeros((n, 3), dtype=np.float32),
        action=np.zeros((n, 2), dtype=np.float32),
    )
    ckpt = os.path.join(tmpdir, "dagger.pt")
    cfg = load_config("configs/scenario.yaml")
    cfg["dagger"].update({
        "n_rounds": 2, "rollouts_per_round": 1, "epochs": 1,
        "beta_0": 0.5, "decay": 0.7,
    })
    cfg["bc"].update({"batch_size": 16, "val_split": 0.25, "lr": 1e-3})
    policy = DAggerTrainer(cfg).train(expert, ckpt)
    assert isinstance(policy, BasePolicy)
    round1 = f"{ckpt}.round1.npz"
    assert os.path.exists(round1)
    assert len(np.load(round1)["bev"]) > n
    assert os.path.exists(f"{ckpt}.dagger_meta.json")
