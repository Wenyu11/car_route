"""Train compact BC and PPO steering policies for strict square corners."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from carroute.common.config import load_config
from carroute.model.checkpoint import save_actor, write_manifest
from carroute.model.registry import build_model
from carroute.eval.offline import score
from carroute.planning.square_expert import SquareExpert
from carroute.perception.cone_fitting import features
from carroute.simulated.registry import build_env
from carroute.train.base import Trainer


def collect(env, count, seed, teacher, bc):
    rng = np.random.default_rng(seed)
    inputs, outputs = [], []
    successes = 0
    for i in range(count):
        env.reset(seed=seed + i)
        while True:
            # Include off-track states, also when the exploratory trajectory fails.
            for noise in (0., 1.):
                pose = env.pose + noise * rng.normal(0., bc["pose_jitter"])
                inputs.append(features(pose))
                outputs.append([teacher(pose)])
            u = np.clip(teacher(env.pose) + rng.normal(0, bc["exploration"]), -1., 1.)
            _, _, done, timeout, info = env.step([u])
            if done or timeout:
                successes += int(info["success"])
                break
    return torch.tensor(np.array(inputs)), torch.tensor(outputs, dtype=torch.float32), successes


def _train(config, out):
    if out.resolve() == (Path(__file__).resolve().parents[2] / "checkpoints/square").resolve():
        raise ValueError("Choose a new output directory to preserve the released weights")
    out.mkdir(parents=True, exist_ok=True)
    hp = config["square"]
    seed = hp["seed"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = build_env(config, "square")
    bc = hp["bc"]
    x, y, successes = collect(env, hp["demos"], seed, SquareExpert(config), bc)
    print("Teacher rollouts", successes, "/", hp["demos"], "samples", len(x), flush=True)
    net = build_model("square", config)
    optim = torch.optim.Adam(net.parameters(), lr=bc["lr"])
    for epoch in range(hp["epochs"]):
        if epoch == hp["epochs"] * 4 // 5:
            optim.param_groups[0]["lr"] = bc["final_lr"]
        for ids in torch.randperm(len(x)).split(bc["batch_size"]):
            loss = nn.functional.mse_loss(net(x[ids]), y[ids])
            optim.zero_grad()
            loss.backward()
            optim.step()
    save_actor(net, out / "bc.npz")
    metrics = dict(seed=seed, samples=len(x), teacher_success=successes, validation_n=64)
    metrics["bc_success"] = score(env, net, seed + 10000)
    print(metrics, flush=True)
    options = dict(hp["ppo"])
    policy_kwargs = dict(activation_fn=nn.ReLU, log_std_init=options.pop("log_std_init"),
                         net_arch=dict(pi=list(net.hidden), vf=list(net.hidden)))
    ppo = PPO("MlpPolicy", build_env(config, "square"), device="cpu", seed=seed,
              policy_kwargs=policy_kwargs, **options)
    policy = nn.Sequential(*ppo.policy.mlp_extractor.policy_net, ppo.policy.action_net)
    policy.load_state_dict(net.state_dict())
    ppo.learn(total_timesteps=hp["ppo_steps"])
    save_actor(policy, out / "ppo.npz")
    metrics["ppo_success"] = score(env, policy, seed + 10000)
    print(metrics, flush=True)
    (out / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    write_manifest(out, config)
    return policy


class SquareTrainer(Trainer):
    name = "square"

    def train(self, out):
        self.model = _train(self.config, Path(out))
        return self.model

    def save(self, path):
        save_actor(self.model, path)


def train(config, out):
    return SquareTrainer(config).train(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/square.yaml")
    p.add_argument("--out", type=Path, default=Path("artifacts/square"))
    args = p.parse_args(argv)
    from carroute.train.registry import build_trainer
    build_trainer("square", load_config(args.config)).train(args.out)


if __name__ == "__main__":
    main()
