"""RL 训练：SB3 PPO，从 BC 权重热启动特征提取器。"""
import argparse

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from carroute.common.config import load_config
from carroute.model.bev_cnn import ActionNet
from carroute.model.features import CarRouteFeaturesExtractor
from carroute.simulated.kinematic_env import KinematicEnv
from carroute.train.base import Trainer
from carroute.train.callbacks import TrainLogCallback


def warmstart(model, bc_path, log_std=-0.7, value_init=50.0):
    """把 BC 的整个策略网络（特征提取器 + 动作头）复制到 PPO，实现 LbC 式热启动。

    BC 的 ActionNet.head = Linear(160,128) ReLU Linear(128,128) ReLU Linear(128,2)；
    PPO 的 policy_net(pi=[128,128], activation_fn=ReLU) + action_net 与之逐层对应。
    SB3 默认 MlpExtractor 激活是 Tanh，必须显式传 activation_fn=nn.ReLU 才能与 BC 的
    ReLU 对齐——否则拷贝的权重在 Tanh 下饱和，确定性输出与 BC 严重不一致，闭环直接崩成
    全碰撞。当前 BC 为线性输出，环境和 SB3 predict 均裁剪到 [-1,1]。

    log_std/value_init 可配置：探索噪声过大（std≈0.5）会让示范策略漂移、回报塌成强负，
    价值函数初始化过高会放大首轮 advantage 把策略拉崩；从高成功率的 BC 示范热启动时
    应减小探索（log_std≈-1.5）并把价值初值设中性（value_init=0）。
    """
    obs_space = model.observation_space
    h, w = obs_space["bev"].shape[1], obs_space["bev"].shape[2]
    net = ActionNet(bev_h=h, bev_w=w, state_dim=3)
    net.load_state_dict(torch.load(bc_path, map_location="cpu"))
    ext = model.policy.features_extractor
    ext.bev_encoder.load_state_dict(net.bev_encoder.state_dict())
    ext.state_encoder.load_state_dict(net.state_encoder.state_dict())
    pn = model.policy.mlp_extractor.policy_net
    pn[0].load_state_dict(net.head[0].state_dict())   # Linear(160,128)
    pn[2].load_state_dict(net.head[2].state_dict())   # Linear(128,128)
    model.policy.action_net.load_state_dict(net.head[4].state_dict())  # Linear(128,2)
    with torch.no_grad():
        model.policy.log_std.data.fill_(log_std)  # 探索噪声；过大→示范漂移、回报强负
        # 价值函数热启动：默认置为常数≈成功回报；从强 BC 示范热启动时用 value_init=0 更稳
        vn = model.policy.value_net
        vn.weight.zero_()
        vn.bias.fill_(value_init)
    print(f"warm-started full policy (features + action head + value) from {bc_path} "
          f"(log_std={log_std}, value_init={value_init})")


def make_env(config, seed):
    def _f():
        # Monitor 包装：把每回合 return/length 写进 info["episode"]，
        # 使 SB3 能统计 rollout/ep_rew_mean，供训练曲线记录。
        return Monitor(KinematicEnv(config, seed=seed))

    return _f


class RLTrainer(Trainer):
    name = "rl"

    def train(self, bc_path, checkpoint_path):
        rl = self.config["rl"]
        n_envs = rl.get("n_envs", 4)
        seed = rl.get("seed", 0)
        env_fns = [make_env(self.config, seed + i) for i in range(n_envs)]
        vec_kind = rl.get("vec_env") or ("subproc" if n_envs > 1 else "dummy")
        if vec_kind == "subproc" and n_envs > 1:
            # 环境步进是纯 numpy 计算，单进程 DummyVecEnv 会成为瓶颈（约 20 step/s）。
            # 用子进程并行采集，把 env 吞吐扩到多核。
            vec = SubprocVecEnv(env_fns, start_method="spawn")
            print(f"vec_env: SubprocVecEnv x{n_envs}")
        else:
            vec = DummyVecEnv(env_fns)
            print(f"vec_env: DummyVecEnv x{n_envs}")

        policy_kwargs = dict(
            features_extractor_class=CarRouteFeaturesExtractor,
            features_extractor_kwargs=dict(bev_out=128, state_out=32),
            net_arch=dict(pi=[128, 128], vf=[128, 128]),  # 与 ActionNet.head 对齐，便于完整热启动
            activation_fn=nn.ReLU,  # 关键：与 ActionNet.head 的 ReLU 对齐，否则热启动权重在默认 Tanh 下饱和
        )
        model = PPO(
            "MultiInputPolicy",
            vec,
            verbose=1,
            learning_rate=rl.get("lr", 3e-4),
            n_steps=rl.get("n_steps", 2048),
            batch_size=rl.get("batch_size", 64),
            gamma=rl.get("gamma", 0.99),
            gae_lambda=rl.get("gae_lambda", 0.95),
            ent_coef=rl.get("ent_coef", 0.0),
            target_kl=rl.get("target_kl"),
            n_epochs=rl.get("n_epochs", 10),
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=rl.get("device", "auto"),
        )
        if bc_path:
            warmstart(
                model,
                bc_path,
                log_std=rl.get("warm_log_std", -0.7),
                value_init=rl.get("warm_value_init", 50.0),
            )
        log_path = rl.get("log_path", "artifacts/rl_train_log.csv")
        model.learn(
            total_timesteps=rl.get("total_timesteps", 200000),
            callback=TrainLogCallback(log_path),
        )
        model.save(checkpoint_path)
        print(f"saved RL model -> {checkpoint_path}.zip")
        print(f"training curve -> {log_path}")
        self.model = model
        return model

    def save(self, path):
        self.model.save(path)


def train(config, bc_path, checkpoint_path):
    return RLTrainer(config).train(bc_path, checkpoint_path)


def main(argv=None):
    p = argparse.ArgumentParser(description="RL (PPO) 训练")
    p.add_argument("--config", default="configs/rl.yaml")
    p.add_argument("--bc", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--total-timesteps", type=int, default=None)
    p.add_argument("--n-envs", type=int, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    config = load_config(args.config)
    if args.total_timesteps is not None:
        config["rl"]["total_timesteps"] = args.total_timesteps
    if args.n_envs is not None:
        config["rl"]["n_envs"] = args.n_envs
    if args.device is not None:
        config["rl"]["device"] = args.device
    bc = args.bc if args.bc is not None else config["rl"].get("bc_init")
    ckpt = args.checkpoint or config["rl"].get("checkpoint", "artifacts/rl")
    train(config, bc, ckpt)


if __name__ == "__main__":
    main()
