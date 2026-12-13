"""Offline deterministic evaluation shared by training and checkpoint checks."""
import torch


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
