"""诊断：专家控制器在 KinematicEnv 里为何 0/5 成功。"""
import numpy as np

from carroute.common.config import load_config
from carroute.simulated.kinematic_env import KinematicEnv
from carroute.common.geometry import project_to_path, heading_error

cfg = load_config("configs/scenario.yaml")
cfg["scenario"]["turn_direction"] = "left"
env = KinematicEnv(cfg)
obs, info = env.reset(seed=0)
print(f"goal = {env.goal:.2f}")
print(f"path shape = {env.path.shape}")
print(f"cones count = {len(env.cones)}")
x, y, yaw = env.ego_pose()
print(f"start pos = ({x:.2f}, {y:.2f}) yaw={yaw:.2f}")

for i in range(300):
    act = env.expert_action()
    obs, rew, done, trunc, info = env.step(act)
    x, y, yaw = env.ego_pose()
    s, lat, tyaw = project_to_path(env.path, np.array([x, y]))
    herr = heading_error(tyaw, yaw)
    if i % 5 == 0 or done or trunc:
        print(
            f"step {i:3d} | act=[{act[0]:+.3f},{act[1]:+.3f}] "
            f"pos=({x:+6.2f},{y:+6.2f}) yaw={yaw:+5.2f} "
            f"s={s:6.2f} lat={lat:+5.2f} herr={herr:+5.2f} v={env.speed():4.2f} "
            f"collided={info['collided']} | info={info['reason']} rew={rew:+.2f}"
        )
    if done or trunc:
        print(f"TERMINATED at step {i}: reason={info['reason']} success={info['success']}")
        break
else:
    print("no termination in 300 steps")
