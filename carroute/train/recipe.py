"""Headless equivalent of Studio's synthetic trial."""

import argparse
from pathlib import Path
import torch

from carroute.common.config import load_config
from carroute.data.drives import fingerprint, load_drives
from carroute.eval.report import evaluate
from carroute.studio.contracts import Recipe
from carroute.train.algorithms import Pipeline
from carroute.train.pipeline import run_pipeline, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=2190)
    args = parser.parse_args()
    torch.set_num_threads(2)
    doc = Recipe.model_validate_json(args.recipe.read_bytes())
    cfg = doc.profile.build(load_config("configs/four_wheel.yaml"))
    trial = doc.trial
    plan = trial.pipeline or Pipeline()
    test = trial.test
    settings = trial.settings.model_dump()
    keys = [f"sim/{i}" for i in range(trial.first, trial.first + trial.count)]
    plan.preflight(cfg, settings, None, keys, test.model_dump())
    drives = load_drives(cfg, [], trial.count, trial.first)
    cut = min(len(keys) - 2, int(0.8 * len(keys)))
    end = len(keys) - (max(1, len(keys) // 10) if trial.three_way else 0)
    split = dict(
        fingerprint=fingerprint(drives), train=keys[:cut], validation=keys[cut:end], holdout=keys[end:]
    )
    run_pipeline(
        cfg,
        drives,
        split,
        args.out,
        plan,
        settings,
        trial.epochs,
        on_event=lambda **data: print(data, flush=True),
    )
    write_json(args.out / "recipe.json", doc.model_dump())
    report = evaluate(
        cfg,
        args.out / "trajectory.npz",
        test.seed,
        test.pairs,
        "center",
        host="127.0.0.1" if test.mode == "carla" else None,
        port=args.port,
    )
    write_json(args.out / "evaluation.json", report)
    print(report["statistics"])


if __name__ == "__main__":
    main()
