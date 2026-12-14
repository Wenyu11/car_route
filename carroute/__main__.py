"""One CLI for the square and BEV pipelines. Backends are imported on demand."""
import argparse
from importlib import import_module

COMMANDS = {
    "collect": ("carroute.data.collect", "main"),
    "studio": ("carroute.studio.server", "main"),
    "train-square": ("carroute.train.square", "main"),
    "train-bc": ("carroute.train.bc", "main"),
    "train-rl": ("carroute.train.rl", "main"),
    "check-square": ("carroute.eval.check_square", "main"),
    "eval-square": ("carroute.eval.square", "main"),
    "eval-bev": ("carroute.eval.runner", "run_cli"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m carroute")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    module, entry = COMMANDS[args.command]
    getattr(import_module(module), entry)(args.args)


if __name__ == "__main__":
    main()
