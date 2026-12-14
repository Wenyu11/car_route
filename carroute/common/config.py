"""One DR profile, with an optional separate private geometry file."""
from pathlib import Path

import yaml


def load_config(path="configs/real.yaml", vehicle=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if vehicle:
        cfg["vehicle"] = yaml.safe_load(Path(vehicle).read_text(encoding="utf-8-sig"))
    return cfg
