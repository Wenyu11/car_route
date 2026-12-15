"""Aggregate simulated requests and executed angles separately at 10 Hz."""

import numpy as np

from carroute.simulated.four_wheel import WHEELS


def signals(ep):
    frames = [f for f in ep.get("frames", []) if "target_deg" in f]
    if not frames:
        return dict(onset=-1, release=-1, slew=0.0, decisions=0, changed=0)
    commands = np.array([[f["target_deg"][k] for k in WHEELS] for f in frames])
    active = np.flatnonzero(np.max(np.abs(commands), axis=1) > 1.0)
    choices = [f["decision"] for f in frames if "decision" in f]
    return dict(
        onset=int(active[0]) if len(active) else -1,
        release=int(active[-1] + 1) if len(active) else -1,
        slew=float(np.abs(np.diff(commands, axis=0)).sum()),
        changed=sum(r["locked"] != r["geometric"] for r in choices),
        decisions=len(choices),
    )


def controls(report):
    limits = report.get("vehicle", {}).get("steering")
    if not limits:
        return None
    counts, hits, violations, speeds, latencies, episodes = 0, 0, 0, [], [], []
    for ep in report["episodes"]:
        frames = ep.get("frames", [])
        if not any("target_deg" in f for f in frames):
            continue
        episodes.append(signals(ep))
        latencies.extend(f["inference_ms"] for f in frames if "inference_ms" in f)
        for k, limit in limits.items():
            requests = np.array([f["target_deg"][k] for f in frames if "target_deg" in f])
            measured = np.array([f["wheel_deg"][k] for f in frames if "wheel_deg" in f])
            distances = np.minimum(requests - limit["min_deg"], limit["max_deg"] - requests)
            counts += len(requests)
            hits += int(np.count_nonzero(distances <= 0.1))
            violations += int(np.count_nonzero(distances < -1e-6))
            rates = 10 * np.abs(np.diff(measured))
            violations += int(np.count_nonzero(rates > limit["rate_deg_s"] + 1e-6))
            if len(rates):
                speeds.append(float(rates.max()))
    if not episodes:
        return None
    return dict(
        decisions=sum(r["decisions"] for r in episodes),
        changed=sum(r["changed"] for r in episodes),
        mean_total_change_deg=float(np.mean([r["slew"] for r in episodes])),
        near_lock_rate=hits / counts,
        limit_violations=violations,
        max_wheel_rate_deg_s=max(speeds, default=None),
        inference_p95_ms=float(np.quantile(latencies, 0.95)) if latencies else None,
    )
