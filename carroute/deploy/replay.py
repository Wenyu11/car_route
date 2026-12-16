"""Validate an extracted bundle with synthetic cone frames on the selected ORT provider."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from carroute.deploy.contract import ATOL_DEG
from carroute.deploy.runtime import ConeReplay, OnnxSteering, PROVIDERS


def check(folder, provider="cpu"):
    folder = Path(folder)
    model = OnnxSteering.open(folder, provider=provider)
    stream = ConeReplay(model)
    replay = json.loads((folder / "replay.json").read_bytes())
    times = []
    errors = []
    for sample in replay:
        start = perf_counter()
        output = stream.push(**sample["frame"])
        if sample["status"] != output["status"]:
            raise ValueError(f"不同的推理状态 {output['status']}")
        if output["valid"]:
            times.append((perf_counter() - start) * 1e3)
            errors.append(np.abs(np.array(output["target_deg"]) - sample["target_deg"]))
    if not errors or not np.isfinite(errors).all() or np.max(errors) > ATOL_DEG:
        raise ValueError("回放误差超过 FP32 比对阈值")
    return dict(
        providers=model.session.get_providers(),
        frames=len(replay),
        predictions=len(errors),
        max_error_deg=np.max(errors, axis=0).tolist(),
        smoke_latency_ms=dict(zip(["p50", "p95", "p99"], np.percentile(times, [50, 95, 99]).tolist())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--provider", choices=list(PROVIDERS), default="cpu")
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.provider), indent=2))


if __name__ == "__main__":
    main()
