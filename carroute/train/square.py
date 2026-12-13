"""Train compact BC and PPO steering policies for strict square corners."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from carroute.common.config import load_config
from carroute.model.square import actor, features, save_actor
from carroute.simulated.square import SquareEnv, teacher


def collect(env, count, seed):
    rng = np.random.default_rng(seed)
    inputs, outputs = [], []
    successes = 0
    for i in range(count):
        env.reset(seed=seed + i)
        while True:
            # Include off-track states, also when the exploratory trajectory fails.
            for noise in (0., 1.):
                pose = env.pose + noise * rng.normal(0., [.24, .20, .09])
                inputs.append(features(pose))
                outputs.append([teacher(pose)])
            u = np.clip(teacher(env.pose) + rng.normal(0, .045), -1., 1.)
            _, _, done, timeout, info = env.step([u])
            if done or timeout:
                successes += int(info["success"])
                break
    return torch.tensor(np.array(inputs)), torch.tensor(outputs, dtype=torch.float32), successes


def score(env, net, seed, count=64):
    ok = 0
    with torch.no_grad():
        for i in range(count):
            obs, _ = env.reset(seed=seed + i)
            while True:
                u = net(torch.from_numpy(obs)).clamp(-1, 1).numpy()
                obs, _, done, timeout, info = env.step(u)
                if done or timeout:
                    ok += int(info["success"])
                    break
    return ok


def train(config, out):
    out.mkdir(parents=True, exist_ok=True)
    hp = config["square"]
    seed = hp["seed"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = SquareEnv(config)
    x, y, successes = collect(env, hp["demos"], seed)
    print("Teacher rollouts", successes, "/", hp["demos"], "samples", len(x), flush=True)
    net = actor()
    optim = torch.optim.Adam(net.parameters(), lr=.002)
    for epoch in range(hp["epochs"]):
        if epoch == hp["epochs"] * 4 // 5:
            optim.param_groups[0]["lr"] = .0003
        for ids in torch.randperm(len(x)).split(512):
            loss = nn.functional.mse_loss(net(x[ids]), y[ids])
            optim.zero_grad()
            loss.backward()
            optim.step()
    save_actor(net, out / "bc.npz")
    metrics = dict(seed=seed, samples=len(x), teacher_success=successes, validation_n=64)
    metrics["bc_success"] = score(env, net, seed + 10000)
    print(metrics, flush=True)
    ppo = PPO("MlpPolicy", SquareEnv(config), device="cpu", seed=seed,
              n_steps=1024, batch_size=128, n_epochs=3, learning_rate=1e-5,
              target_kl=.01, policy_kwargs=dict(activation_fn=nn.ReLU, log_std_init=-3.,
              net_arch=dict(pi=[64, 64], vf=[64, 64])))
    policy = nn.Sequential(*ppo.policy.mlp_extractor.policy_net, ppo.policy.action_net)
    policy.load_state_dict(net.state_dict())
    ppo.learn(total_timesteps=hp["ppo_steps"])
    save_actor(policy, out / "ppo.npz")
    metrics["ppo_success"] = score(env, policy, seed + 10000)
    print(metrics, flush=True)
    (out / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/square.yaml")
    p.add_argument("--out", type=Path, default=Path("artifacts/square"))
    args = p.parse_args()
    train(load_config(args.config), args.out)
