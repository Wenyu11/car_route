"""Paired, synthetic-only model comparison and stable candidate regression."""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
from statistics import mean

from carroute.diagnostics import signals
import torch

from carroute.common.config import load_config
from carroute.eval.report import evaluate
from carroute.eval.acceptance import export_report

STRESS = {
    "nominal": {},
    "offset15": {"start_jitter": 0.15},
    "offset30": {"start_jitter": 0.30},
    "drop15": {"dropout": 0.15},
    "drop30": {"dropout": 0.30},
    "noise10": {"noise_std": 0.10},
    "noise15": {"noise_std": 0.15},
    "cold": {"history_before_entry": 0},
    "short": {"kind": "short_range_corner_v1"},
}


def check_seeds(meta, seed, pairs):
    prior = (meta.get("parent") or {}).get("lineage", {})
    seen = set(meta.get("extra_seeds", []))
    for data in (prior, meta.get("selection", {})):
        for split in ("train", "validation", "holdout"):
            seen.update(int(k[4:].split("@")[0]) for k in data.get(split, []) if k.startswith("sim/"))
    if seen.intersection(range(seed, seed + pairs)):
        raise ValueError("评估布局与模型数据重叠")


def run(cfg, weights, name, out, port, pairs, release, short=False):
    record = weights.parent / "run.json"
    meta = json.loads(record.read_text(encoding="utf8")) if record.exists() else {}
    if short:
        suites = [(str(seed), seed, STRESS["short"], rpc) for seed in (95200, 99800) for rpc in (None, port)]
    elif release:
        suites = [(str(seed), seed, {}, rpc) for seed in (97000, 98000) for rpc in [None, port]]
    else:
        suites = [(key, 99000 + 100 * i, options, None) for i, (key, options) in enumerate(STRESS.items())]
    for suite, seed, options, rpc in suites:
        check_seeds(meta, seed, pairs)
        scene = deepcopy(cfg)
        scene["scenario"].update(options)
        if name == "geometry":
            scene["scenario"]["prediction_weight"] = 0.0
        job = f"{name}-{suite}-{'carla' if rpc else 'offline'}"
        report = evaluate(
            scene,
            weights,
            seed,
            pairs,
            "center",
            host="127.0.0.1" if rpc else None,
            port=rpc or 2190,
            town="Town10HD_Opt" if rpc else None,
        )
        report["run"] = job
        report["dataset"] = dict(split_hashes=meta.get("split_hashes"))
        if release:
            report["release"] = dict(
                mode="both", seed=seed, pairs=pairs, threshold=100 if seed == 97000 else 90
            )
        summary = export_report(report, "summary.json")
        extra = [signals(e) for e in report["episodes"]]
        stats = summary["statistics"]
        with (out / (job + ".json")).open("x", encoding="utf8") as f:
            json.dump(summary, f, indent=2)
        print(job, stats["passed"], stats["total"], stats["min_gap"], flush=True)
        yield dict(
            name=name,
            suite=suite,
            seed=seed,
            environment=summary["environment"],
            sha256=summary["sha256"],
            passed=stats["passed"],
            total=stats["total"],
            min_gap=stats["min_gap"],
            p05=stats["p05_gap"],
            mean_gap=stats["mean_gap"],
            verdict=stats.get("verdict", ""),
            mean_total_change_deg=mean(x["slew"] for x in extra),
            decisions=sum(x["decisions"] for x in extra),
            changed=sum(x["changed"] for x in extra),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="append", required=True, help="name=path, geometry disables scoring"
    )
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release", action="store_true")
    mode.add_argument("--short", action="store_true", help="9 m paired comparison in both environments")
    parser.add_argument("--port", type=int, default=2190)
    parser.add_argument("--pairs", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.pairs <= 100 or (args.release and args.pairs != 30):
        parser.error("Use 30 layout pairs for release")
    cfg = load_config("configs/four_wheel.yaml")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    writer = None
    failed = False
    with (args.out / "comparison.csv").open("x", newline="", encoding="utf8") as f:
        for value in args.model:
            name, path = value.split("=", 1)
            if not name.isidentifier():
                parser.error("Use a short identifier")
            weights = Path(path)
            for row in run(cfg, weights, name, args.out, args.port, args.pairs, args.release, args.short):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                failed |= row["verdict"] not in ("", "passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
