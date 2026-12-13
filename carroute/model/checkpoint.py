"""Portable square-v1 checkpoints and experiment provenance."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from carroute.model.square import HIDDEN, SquareActor, validate_hidden
from carroute.perception.cone_fitting import FEATURE_SCALE


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract(hidden=HIDDEN):
    return {"format_version": 1, "model": "square", "layers": [3, *hidden, 1],
            "input": ["x_m", "y_m", "yaw_rad"], "scale": list(FEATURE_SCALE),
            "output": "mirrored_steer", "activation": "relu"}


def write_manifest(folder, config):
    folder = Path(folder)
    weights = {name: digest(folder / name) for name in ("bc.npz", "ppo.npz")}
    sections = ("vehicle", "sensor", "carla", "scenario", "expert", "env", "reward", "square")
    hidden = validate_hidden(config["square"].get("hidden", HIDDEN))
    manifest = {**contract(hidden), "weights": weights,
                "config": {key: config[key] for key in sections}}
    (folder / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


def save_actor(net, path):
    # No Python pickle or SB3 class dependencies in the inference file.
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def load_actor(path):
    path = Path(path)
    metadata = path.with_name("metadata.json")
    hidden = HIDDEN
    if metadata.exists():
        manifest = json.loads(metadata.read_text(encoding="utf8"))
        hidden = validate_hidden(manifest.get("layers", [])[1:-1])
        if any(manifest.get(k) != v for k, v in contract(hidden).items()):
            raise ValueError("Incompatible square model or input format")
        if manifest["weights"].get(path.name) != digest(path):
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as weights:
        if not metadata.exists():
            # Standalone exports from older runs have no sidecar.
            sizes = [weights[f"{i}.weight"].shape[0] for i in range(0, len(weights.files) - 2, 2)]
            hidden = validate_hidden(sizes)
        net = SquareActor(hidden)
        net.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    return net.eval()
