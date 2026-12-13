"""端到端验证：CARLA 环境下跑专家（纯跟踪 + PI 速度）一个直角转弯集。"""
import sys, time
import numpy as np

def main():
    from carroute.common.config import load_config
    from carroute.simulated.carla_env import CarRouteEnv

    cfg = load_config("configs/scenario.yaml")
    cfg["scenario"]["turn_direction"] = sys.argv[1] if len(sys.argv) > 1 else "right"

    env = CarRouteEnv(cfg, seed=0)
    t0 = time.time()
    obs, _ = env.reset()
    print("reset done in %.1fs" % (time.time() - t0))

    traj = []
    done = False
    step = 0
    while not done and step < 400:
        a = env.expert_action()
        obs, r, done, trunc, info = env.step(a)
        x, y, yaw = env._ego_pose()
        traj.append((x, y, yaw, info["s"], info["lateral"]))
        step += 1
        if step % 20 == 0:
            print("step=%d s=%.1f lateral=%.2f speed=%.2f steer=%.2f thr=%.2f" % (
                step, info["s"], info["lateral"], info["speed"], a[0], a[1]))

    print("RESULT: step=%d success=%s reason=%s s=%.2f lateral=%.2f" % (
        step, info.get("success"), info.get("reason"), info.get("s"), info.get("lateral")))
    print("trajectory start: (%.1f, %.1f) yaw=%.2f" % traj[0][:3])
    print("trajectory end:   (%.1f, %.1f) yaw=%.2f" % traj[-1][:3])
    print("final ego pose: (%.2f, %.2f, %.2f)" % env._ego_pose())

    env.close()
    return 0

if __name__ == "__main__":
    sys.exit(main())
