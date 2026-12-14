"""Offline deterministic evaluation shared by training and checkpoint checks."""
import torch


@torch.no_grad()
def rollout(env, net, seed, record=None):
    obs, _ = env.reset(seed=seed)
    while True:
        u = net(torch.from_numpy(obs)).clamp(-1, 1).numpy()
        before = env.pose.copy() if record else None
        obs, _, done, timeout, info = env.step(u)
        if record:
            record(before, float(u[0]), info)
        if done or timeout:
            return info


def score(env, net, seed, count=64):
    return sum(int(rollout(env, net, seed + i)["success"]) for i in range(count))
