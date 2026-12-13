"""CARLA 策略评估（薄入口，逻辑在 carroute.eval.runner）。"""
import sys

from carroute.eval.runner import run_cli


if __name__ == "__main__":
    run_cli(sys.argv[1:], "carla")
