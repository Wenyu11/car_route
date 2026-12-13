"""记录 CARLA 策略轨迹（薄入口，逻辑在 carroute.eval.report）。"""
import sys

from carroute.eval.report import run_cli_traj


if __name__ == "__main__":
    run_cli_traj(sys.argv[1:])
