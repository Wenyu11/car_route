"""Optional Gymnasium training, portable numeric NPZ inference without SB3 or pickle."""

from io import BytesIO
from hashlib import sha256
import json

import numpy as np
import torch
from torch import nn

from carroute.data.trajectory import TrajectorySpec
from carroute.eval.four_wheel import episode
from carroute.model.registry import load_model
from carroute.scenarios.registry import resolve

ARCH = "timing_ppo_v1"


class TimingPolicy:
    architecture = ARCH

    def __init__(self, cfg, file):
        with np.load(file, allow_pickle=False) as z:
            contract = json.loads(str(z["contract"]))
            # Only controlled sensing and starting perturbations may vary in a stress suite.
            variable = {"kind", "dropout", "noise_std", "history_before_entry", "start_jitter"}

            def physical(sc):
                return {k: v for k, v in sc.items() if k not in variable}

            if contract["vehicle"] != cfg["vehicle"] or physical(contract["scenario"]) != physical(
                cfg["scenario"]
            ):
                raise ValueError("规划策略和车型场景不一致")
            raw = z["trajectory"].tobytes()
            if sha256(raw).hexdigest() != contract["frozen"]:
                raise ValueError("冻结的轨迹权重损坏")
            self.net = load_model(BytesIO(raw), cfg["sensor"], TrajectorySpec())
            self.actor = nn.Sequential(
                nn.Linear(9, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2)
            )
            self.actor.load_state_dict(
                {k: torch.from_numpy(z["actor." + k]) for k in self.actor.state_dict()}
            )
            self.actor.eval()

    def predict(self, obs):
        return self.net.predict(obs)

    @torch.no_grad()
    def choose(self, features):
        return bool(self.actor(torch.from_numpy(features)).argmax().item())


def train(cfg, weights, options, directory, seed, check, progress):
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    net = load_model(weights, cfg["sensor"], TrajectorySpec())
    stats, history, used = [], [], set()

    class TimingEnv(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(9,), dtype=np.float32)
        action_space = gym.spaces.Discrete(2)
        index = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            for _ in range(10):
                check()
                current = params["first"] + self.index // 2
                sign = 1 if self.index % 2 == 0 else -1
                self.index += 1
                used.add(current)
                self.gen = episode(cfg, net, current, sign, None, resolve(cfg).observe)
                try:
                    return next(self.gen), {}
                except StopIteration:
                    continue
            raise ValueError("连续 10 个场次没有可学习的规划决策")

        def step(self, action):
            check()
            try:
                return self.gen.send(bool(action)), 0.0, False, False, {}
            except StopIteration as done:
                ep = done.value
            good = ep["reason"] == "success"
            poses = np.array([r["rear_pose_dr"] for r in ep["frames"]])
            angles = np.array([list(r["target_deg"].values()) for r in ep["frames"] if "target_deg" in r])
            terms = dict(
                outcome=1.0 if good else -1.0,
                gap=float(np.clip(ep["min_gap_m"], -0.5, 0.5)),
                heading=-abs(abs(poses[-1, 2]) - 90) / 90,
                smooth=-float(np.abs(np.diff(angles, axis=0)).sum()) / 200,
                progress=float(np.clip(abs(poses[-1, 1]) / cfg["scenario"]["exit_len"], 0, 1)),
            )
            reward = sum(params["reward"][k] * v for k, v in terms.items())
            stats.append({**terms, "reward": reward, "success": float(good)})
            return np.zeros(9, np.float32), float(reward), True, False, {"reason": ep["reason"]}

    class Monitor(BaseCallback):
        def _on_step(self):
            check()
            if self.num_timesteps % 8 == 0:
                progress(self.num_timesteps, params["steps"])
            return True

        def record_update(self):
            row = dict(steps=self.num_timesteps, episodes=len(stats))
            for key in ("reward", "success", *params["reward"]):
                row[key] = float(np.mean([v[key] for v in stats[-50:]])) if stats else 0.0
            for key in ("policy_gradient_loss", "value_loss", "entropy_loss"):
                row[key] = float(self.logger.name_to_value.get("train/" + key, 0.0))
            history.append(row)

        def _on_rollout_start(self):
            if self.num_timesteps:
                self.record_update()

        def _on_training_end(self):
            self.record_update()

    params = options
    monitor = Monitor()
    model = PPO(
        "MlpPolicy",
        TimingEnv(),
        device="cpu",
        seed=seed,
        learning_rate=params["learning_rate"],
        n_steps=params["rollout"],
        batch_size=params["batch"],
        gamma=0.99,
        verbose=0,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
    )
    model.learn(total_timesteps=params["steps"], callback=monitor)
    actor = nn.Sequential(*list(model.policy.mlp_extractor.policy_net.children()), model.policy.action_net)
    raw = weights.read_bytes()
    contract = dict(
        format=ARCH, vehicle=cfg["vehicle"], scenario=cfg["scenario"], frozen=sha256(raw).hexdigest()
    )
    np.savez_compressed(
        directory / "trajectory.npz",
        contract=json.dumps(contract),
        trajectory=np.frombuffer(raw, np.uint8),
        **{"actor." + k: v.detach().cpu().numpy() for k, v in actor.state_dict().items()},
    )
    return dict(ppo=history[-1], history=history), sorted(used)
