"""Single entry point for the DR trajectory pipeline."""
import argparse
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path

import torch

from carroute.common.config import load_config
from carroute.data.drives import load_drives, train_selected, fingerprint
from carroute.data.trajectory import TrajectorySpec
from carroute.eval.corner import run
from carroute.model.trajectory import RearTrajectory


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
            else:
                p.add_argument("--report", type=Path, action="append", default=[])
                p.add_argument("--port", type=int, default=8765)
        else:
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=2000)
            p.add_argument("--town")
        if command == "evaluate":
            p.add_argument("--weights", type=Path, required=True)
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
            return serve(cfg, drives, args.out or Path("artifacts/studio-dr"), args.epochs, args.port, args.report)
        if args.selection:
            selection = json.loads(args.selection.read_text(encoding="utf8"))
        elif args.real:
            parser.error("Use studio to split real drives and supply --selection")
        else:
            keys = list(drives)
            cut = int(.8*len(keys))
            selection = dict(fingerprint=fingerprint(drives), train=keys[:cut], validation=keys[cut:])
        metrics = train_selected(cfg, drives, selection, args.out or "artifacts/dr", args.epochs,
                                 lambda e, loss: print(e, loss, flush=True))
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
    model = RearTrajectory(cfg["sensor"], TrajectorySpec()).restore(args.weights)
    session = nullcontext()
    if not args.offline:
        from carroute.simulated.server import Scene
        session = closing(Scene(cfg, args.host, args.port, args.town, args.watch))
    with session as scene:
        motion = "four_wheel_kinematic" if four_wheel else "rear_axle_kinematic"
        report = dict(site=scene.info if scene else None, motion=motion, start=args.start,
                      sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                      vehicle=cfg["vehicle"], scenario=cfg["scenario"], episodes=[])
        print(report["site"], flush=True)
        for seed in range(args.seed, args.seed+args.pairs):
            for sign in (1, -1):
                ep = run(cfg, model, seed, sign, scene, args.start)
                report["episodes"].append(ep)
                print(seed, ep["direction"], ep["reason"], round(ep["min_gap_m"], 4), flush=True)
        report["total"] = len(report["episodes"])
        report["passed"] = sum(e["reason"] == "success" for e in report["episodes"])
        report["passed_by_direction"] = {
            side: sum(e["reason"] == "success" and e["direction"] == side for e in report["episodes"])
            for side in ("left", "right")}
        print(f"{report['passed']}/{report['total']} passed")
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf8") as f:
            json.dump(report, f, allow_nan=False)
        if report["passed"]/report["total"] < args.min_rate:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
