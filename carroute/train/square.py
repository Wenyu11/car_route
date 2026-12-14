"""Train compact BC and PPO steering policies for strict square corners."""
import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from torch import nn

from carroute.common.config import load_config
from carroute.data.square import (VALIDATION_COUNT, VALIDATION_OFFSET, arrays,
                                  demonstrations, generate, select)
from carroute.model.checkpoint import save_actor, write_manifest
from carroute.model.registry import build_model
from carroute.eval.offline import score
from carroute.simulated.registry import build_env
from carroute.train.base import Trainer


def collect(env, count, seed, teacher, bc):
    x, y, successes = arrays(list(demonstrations(env, count, seed, teacher, bc)))
    return torch.from_numpy(x), torch.from_numpy(y), successes


class _Progress(BaseCallback):
    def __init__(self, report, total):
        super().__init__()
        self.report, self.total = report, total

    def _on_step(self):
        if self.num_timesteps % 512 == 0:
            self.report("ppo", min(self.num_timesteps, self.total), self.total)
        return True


def _train(config, out, selection=None, report=None):
    if out.resolve() == (Path(__file__).resolve().parents[2] / "checkpoints/square").resolve():
        raise ValueError("Choose a new output directory to preserve the released weights")
    out.mkdir(parents=True, exist_ok=True)
    hp = config["square"]
    seed = hp["seed"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = build_env(config, "square")
    bc = hp["bc"]
    episodes = generate(config)
    if selection is not None:
        episodes = select(episodes, selection)
    inputs, targets, successes = arrays(episodes)
    x, y = torch.from_numpy(inputs), torch.from_numpy(targets)
    print("Teacher rollouts", successes, "/", len(episodes), "samples", len(x), flush=True)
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
        if report:
            report("bc", epoch + 1, hp["epochs"])
    save_actor(net, out / "bc.npz")
    metrics = dict(seed=seed, samples=len(x), teacher_success=successes, validation_n=VALIDATION_COUNT)
    if selection is not None:
        metrics["selection"] = {k: selection[k] for k in ("format", "source", "seeds", "samples")}
    metrics["bc_success"] = score(env, net, seed + VALIDATION_OFFSET, VALIDATION_COUNT)
    print(metrics, flush=True)
    options = dict(hp["ppo"])
    policy_kwargs = dict(activation_fn=nn.ReLU, log_std_init=options.pop("log_std_init"),
                         net_arch=dict(pi=list(net.hidden), vf=list(net.hidden)))
    ppo = PPO("MlpPolicy", build_env(config, "square"), device="cpu", seed=seed,
              policy_kwargs=policy_kwargs, **options)
    policy = nn.Sequential(*ppo.policy.mlp_extractor.policy_net, ppo.policy.action_net)
    policy.load_state_dict(net.state_dict())
    callback = _Progress(report, hp["ppo_steps"]) if report else None
    ppo.learn(total_timesteps=hp["ppo_steps"], callback=callback)
    save_actor(policy, out / "ppo.npz")
    if report:
        report("validating", 0, VALIDATION_COUNT)
    metrics["ppo_success"] = score(env, policy, seed + VALIDATION_OFFSET, VALIDATION_COUNT)
    print(metrics, flush=True)
    (out / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    write_manifest(out, config)
    return policy


class SquareTrainer(Trainer):
    name = "square"

    def train(self, out, selection=None, report=None):
        self.model = _train(self.config, Path(out), selection, report)
        return self.model

    def save(self, path):
        save_actor(self.model, path)


def train(config, out):
    return SquareTrainer(config).train(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/square.yaml")
    p.add_argument("--out", type=Path, default=Path("artifacts/square"))
    p.add_argument("--selection", type=Path, help="Whole-episode JSON manifest saved by studio")
    args = p.parse_args(argv)
    from carroute.train.registry import build_trainer
    selection = json.loads(args.selection.read_text(encoding="utf8")) if args.selection else None
    if args.selection and not isinstance(selection, dict):
        p.error("Expected a saved square selection object")
    build_trainer("square", load_config(args.config)).train(args.out, selection)


if __name__ == "__main__":
    main()
