"""DAgger 训练：迭代「策略 rollout → 专家重标注 → 聚合 → 再 BC」。

数据流：初始专家示范 + 每轮聚合当前策略访问状态上的专家标签，再用聚合数据重新 BC。
聚合 npz 与 source=dagger 元信息在 Phase 6 接入 data/DataStore 统一管理。
"""
import json
import os

import numpy as np

from carroute.simulated.kinematic_env import KinematicEnv
from carroute.train.base import Trainer
from carroute.train.bc import BCTrainer


def _load(path):
    d = np.load(path)
    return {
        "bev": d["bev"].astype(np.float32),
        "state": d["state"].astype(np.float32),
        "action": d["action"].astype(np.float32),
    }


def _merge(a, b):
    if b is None or len(b["bev"]) == 0:
        return a
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in ("bev", "state", "action")}


class DAggerTrainer(Trainer):
    name = "dagger"

    def __init__(self, config):
        super().__init__(config)
        self.env = KinematicEnv(config)

    def _collect(self, policy, beta, rollouts):
        """用当前策略 rollout（β 概率改用专家动作），给访问到的状态打专家标签。"""
        all_bev, all_state, all_action = [], [], []
        for _ in range(rollouts):
            bevs, states, actions = [], [], []
            obs, _ = self.env.reset()
            done = False
            while not done:
                expert_a = self.env.expert_action()
                a = expert_a if np.random.rand() < beta else policy.predict(obs)[0]
                bevs.append(obs["bev"])
                states.append(obs["state"])
                actions.append(expert_a)  # DAgger 标签 = 访问状态上的专家动作
                obs, _, term, trunc, _ = self.env.step(a)
                done = term or trunc
            if bevs:
                all_bev.append(np.array(bevs, dtype=np.float32))
                all_state.append(np.array(states, dtype=np.float32))
                all_action.append(np.array(actions, dtype=np.float32))
        if not all_bev:
            return None
        return {
            "bev": np.concatenate(all_bev, axis=0),
            "state": np.concatenate(all_state, axis=0),
            "action": np.concatenate(all_action, axis=0),
        }

    def train(self, expert_dataset_path, checkpoint_path):
        cfg = self.config["dagger"]
        n_rounds = int(cfg.get("n_rounds", 3))
        beta_0 = float(cfg.get("beta_0", 0.5))
        decay = float(cfg.get("decay", 0.7))
        rollouts = int(cfg.get("rollouts_per_round", 5))
        round_epochs = int(cfg.get("epochs", 10))

        agg = _load(expert_dataset_path)
        policy = None
        for rnd in range(n_rounds):
            tmp = f"{checkpoint_path}.round{rnd}.npz"
            os.makedirs(os.path.dirname(os.path.abspath(tmp)), exist_ok=True)
            np.savez_compressed(tmp, **agg)
            # 轮内 BC：沿用 bc 段配置，仅覆盖 epochs
            sub = dict(self.config)
            sub["bc"] = dict(self.config.get("bc", {}))
            sub["bc"]["epochs"] = round_epochs
            policy = BCTrainer(sub).train(tmp, checkpoint_path)
            if rnd == n_rounds - 1:
                break
            beta = max(0.0, beta_0 * (decay ** rnd))
            new = self._collect(policy, beta, rollouts)
            agg = _merge(agg, new)
            print(f"[DAgger] round {rnd+1}/{n_rounds} beta={beta:.3f} "
                  f"agg_transitions={len(agg['bev'])}")

        meta_path = f"{checkpoint_path}.dagger_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {"source": "dagger", "rounds": n_rounds,
                 "transitions": int(len(agg["bev"]))},
                f, ensure_ascii=False, indent=2,
            )
        return policy


def train(config, expert_dataset_path, checkpoint_path):
    return DAggerTrainer(config).train(expert_dataset_path, checkpoint_path)
