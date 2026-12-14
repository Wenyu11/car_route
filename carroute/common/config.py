"""One DR profile, with an optional separate private geometry file."""
from pathlib import Path
import math

import yaml


def load_config(path="configs/real.yaml", vehicle=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if vehicle:
        cfg["vehicle"] = yaml.safe_load(Path(vehicle).read_text(encoding="utf-8-sig"))
    sc = cfg["scenario"]
    if "kind" in sc:
        from carroute.scenarios.registry import resolve
        if "steering" not in cfg["vehicle"]:
            raise ValueError("Registered scenarios require per-wheel steering configuration")
        resolve(cfg)
    if ("steering" in cfg["vehicle"]) != ("inner_length" in sc):
        raise ValueError("Use per-wheel limits with the strict inner-length scenario")
    if "inner_length" in sc:
        for key in ("inner_length", "half_width", "spacing"):
            low, high = sc[key]
            if not 0 < low <= high < math.inf:
                raise ValueError(f"Invalid range for {key}")
        if not (sc["exit_len"] > max(sc["half_width"]) and 0 <= sc["dropout"] <= 1
                and sc["noise_std"] >= 0 and sc["cone_radius"] > 0 and sc["start_jitter"] >= 0):
            raise ValueError("Invalid cone or scenario parameters")
        # Maximum footprint for CARLA site selection. Each trial has its own entry.
        sc["entry_len"] = max(sc["inner_length"]) + max(sc["half_width"])
    return cfg
