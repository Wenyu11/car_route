"""Single entry point for the DR trajectory pipeline."""
import argparse
import json
from pathlib import Path

import torch

from carroute.common.config import load_config
from carroute.data.drives import load_drives, train_selected, fingerprint
from carroute.eval.report import evaluate
from carroute.model.registry import DEFAULT_MODEL, MODELS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m carroute")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "studio", "check-map", "evaluate"):
        p = commands.add_parser(command)
        p.add_argument("--config", default="configs/real.yaml")
        if command in ("train", "studio"):
            p.add_argument("--real", type=Path, action="append", default=[], help="Local DR JSONL")
            p.add_argument("--sim", type=int, help="Synthetic drive count. Default 60, or 0 with --real")
            p.add_argument("--out", type=Path)
            p.add_argument("--epochs", type=int, default=7)
            if command == "train":
                p.add_argument("--selection", type=Path)
                p.add_argument("--three-way", action="store_true", help="Reserve a separate test split")
                p.add_argument("--architecture", choices=tuple(MODELS), default=DEFAULT_MODEL)
            else:
                p.add_argument("--report", type=Path, action="append", default=[])
                p.add_argument("--port", type=int, default=8765)
                p.add_argument("--carla-port", type=int, help="Enable evaluation on a local CARLA instance")
        else:
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=2000)
            p.add_argument("--town")
        if command == "evaluate":
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--provider", choices=("cpu", "cuda", "tensorrt"), default="cpu",
                           help="ONNX Runtime EP priority for an exported steering .onnx")
            p.add_argument("--vehicle", type=Path, help="Local geometry YAML")
            p.add_argument("--start", choices=["offset", "center", "align"])
            p.add_argument("--seed", type=int, default=70000)
            p.add_argument("--pairs", type=int, default=2)
            p.add_argument("--offline", action="store_true")
            p.add_argument("--watch", action="store_true", help="Draw the configured body in CARLA")
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--min-rate", type=float, default=0.)
    args = parser.parse_args(argv)
    torch.set_num_threads(3 if args.command in ("train", "studio") else 1)
    cfg = load_config(args.config, getattr(args, "vehicle", None))
    if args.command in ("train", "studio"):
        if args.sim is None:
            args.sim = 0 if args.real else 60
        if args.real and (not args.out or args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1])):
            parser.error("Select a controlled --out directory outside this repository for real drives")
        if args.sim < 0 or args.epochs < 1:
            parser.error("Invalid simulation count or epochs")
        drives = load_drives(cfg, args.real, args.sim)
        if args.command == "studio":
            from carroute.studio.server import serve
            return serve(cfg, drives, args.out or Path("artifacts/studio-dr"), args.epochs, args.port, args.report,
                         carla_port=args.carla_port)
        if args.selection:
            if args.three_way:
                parser.error("The selection manifest already defines its own split")
            selection = json.loads(args.selection.read_text(encoding="utf8"))
        elif args.real:
            parser.error("Use studio to split real drives and supply --selection")
        else:
            keys = list(drives)
            cut = int(.8*len(keys))
            end = len(keys)
            if args.three_way:
                if len(keys) < 3:
                    parser.error("--three-way needs at least three simulated drives")
                cut = min(cut, len(keys)-2)
                end -= max(1, len(keys)//10)
            selection = dict(fingerprint=fingerprint(drives), train=keys[:cut],
                             validation=keys[cut:end], holdout=keys[end:])
        metrics = train_selected(cfg, drives, selection, args.out or "artifacts/dr", args.epochs,
                                 lambda e, loss: print(e, loss, flush=True),
                                 settings={"architecture": args.architecture})
        print(json.dumps(metrics, indent=2))
        return

    if args.command == "check-map":
        from carroute.simulated.server import Scene
        print(json.dumps(Scene(cfg, args.host, args.port, args.town).info, indent=2))
        return
    if args.pairs < 1 or args.seed < 0 or not 0 <= args.min_rate <= 1 or (args.offline and args.watch):
        parser.error("Invalid evaluation options")
    if args.out.exists():
        parser.error("Use a new report path")
    four_wheel = "steering" in cfg["vehicle"]
    args.start = args.start or ("center" if four_wheel else "align")
    if four_wheel and args.start != "center":
        parser.error("The four-wheel profile uses --start center")
    def progress(ep):
        print(ep["seed"], ep["direction"], ep["reason"], round(ep["min_gap_m"], 4), flush=True)

    report = evaluate(cfg, args.weights, args.seed, args.pairs, args.start,
                      host=None if args.offline else args.host, port=args.port, town=args.town,
                      watch=args.watch, provider=args.provider, on_start=lambda site: print(site, flush=True), on_episode=progress)
    print(f"{report['passed']}/{report['total']} passed")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False)
    if report["passed"]/report["total"] < args.min_rate:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
