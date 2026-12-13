"""示范采集：专家控制器 rollout → TransitionDataset → DataStore。

统一离线(kinematic)与 CARLA 后端；env 由调用方构造（build_env），可跨 episode 复用。
"""
import argparse

import numpy as np

from carroute.common.config import load_config
from carroute.data.dataset import TransitionDataset
from carroute.data.schema import SCHEMA_VERSION
from carroute.simulated.registry import build_env


def collect_demo(env, episodes, source="training", seed=0, verbose=True):
    """用专家动作采集示范，返回 (TransitionDataset, successes)。

    env: 已构造的 gym.Env（kinematic 或 carla）。每集用 reset(seed=seed+ep) 复现。
    """
    bev, state, actions, ep_ids = [], [], [], []
    successes = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            a = env.expert_action()
            bev.append(obs["bev"])
            state.append(obs["state"])
            actions.append(a)
            ep_ids.append(ep)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        successes += int(info.get("success", False))
        if verbose:
            print(f"ep{ep}: success={info.get('success')} s={info.get('s', 0):.1f} "
                  f"dir={getattr(env, '_current_direction', '?')}")
    arrays = {
        "bev": np.stack(bev).astype(np.float32),
        "state": np.stack(state).astype(np.float32),
        "action": np.stack(actions).astype(np.float32),
        "episode_id": np.array(ep_ids, dtype=np.int32),
    }
    meta = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "episodes": episodes,
        "transitions": len(actions),
        "successes": successes,
    }
    return TransitionDataset(arrays, meta), successes


def collect_to_store(env, episodes, store, source="training", prefix="demos"):
    dataset, successes = collect_demo(env, episodes, source=source)
    path = store.add(dataset, source, prefix=prefix)
    print(f"saved {dataset.n} transitions -> {path}")
    print(f"expert success: {successes}/{episodes}")
    return path, dataset, successes


def main():
    p = argparse.ArgumentParser(description="专家示范采集（离线 / CARLA 统一）")
    p.add_argument("--config", default="configs/scenario.yaml")
    p.add_argument("--backend", choices=["kinematic", "carla"], default="kinematic")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--out", default=None, help="直接写单个 npz（不走 DataStore）")
    p.add_argument("--source", choices=["training", "dagger", "real"], default="training")
    p.add_argument("--store-root", default="data")
    args = p.parse_args()

    config = load_config(args.config)
    episodes = args.episodes or config.get("collect", {}).get("episodes", 20)
    env = build_env(config, args.backend, seed=0)
    try:
        if args.out:
            dataset, successes = collect_demo(env, episodes, source=args.source)
            dataset.save(args.out)
            print(f"saved {dataset.n} transitions -> {args.out}")
            print(f"expert success: {successes}/{episodes}")
        else:
            from carroute.data.store import DataStore

            store = DataStore(args.store_root)
            collect_to_store(env, episodes, store, source=args.source)
    finally:
        env.close()


if __name__ == "__main__":
    main()
