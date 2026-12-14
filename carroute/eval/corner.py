"""Closed loop: detected centres -> rear path -> pursuit -> geometric motion."""
import math
from collections import deque
import numpy as np

from carroute.data.trajectory import TrajectorySpec
from carroute.scenarios.corner import layout, detect
from carroute.simulated.vehicle import Vehicle


def pursuit(path):
    x, y = path[-1]
    if not np.isfinite(path).all() or x <= 0:
        raise ValueError("Invalid future trajectory")
    return 2*y/(x*x+y*y)


def approach(samples, sc, car):
    """Optional simulated entry manoeuvre using four unordered scans in the initial axes."""
    points = np.vstack(samples)
    # Estimate centre from the straight part of the entry. Long lateral returns
    # identify the open arm. No layout, direction label or future pose is used.
    y = points[(points[:, 0] > 0.) & (points[:, 0] < 6.), 1]
    arms = points[np.abs(points[:, 1]) > 4., 1]
    if not len(arms) or not np.any(y > 0.) or not np.any(y < 0.):
        return None
    centre = .5*(np.median(y[y > 0.])+np.median(y[y < 0.]))
    side = np.sign(np.median(arms))
    if not side:
        return None
    shift = centre - side*sc["alignment_offset"]
    # Two equal opposing curvatures. Solve for lateral displacement by bisection.
    n = round(2.4/(sc["speed"]*.1))
    length = n*sc["speed"]*.1
    low, high = 0., car.max_curvature
    if not n or abs(shift) > 2*(1-math.cos(high*length))/high:
        return None
    for _ in range(20):
        k = (low+high)/2
        if 2*(1-math.cos(k*length))/k < abs(shift):
            low = k
        else:
            high = k
    k = math.copysign(k, shift)
    return deque([k]*n + [-k]*n), side


def run(cfg, net, seed, sign, scene=None, start=None):
    if "steering" in cfg["vehicle"]:
        from carroute.eval.four_wheel import run_four_wheel
        if start not in (None, "center"):
            raise ValueError("The four-wheel scenario requires a centre start")
        return run_four_wheel(cfg, net, seed, sign, scene)
    start = start or "align"
    sc = cfg["scenario"]
    car = Vehicle(**cfg["vehicle"])
    spec = TrajectorySpec()
    stream = spec.stream(cfg["sensor"])
    rng = np.random.default_rng(seed+2000000)
    cones = layout(sc, seed, sign)
    if scene is not None:
        cones = scene.place(cones)
    bias = sc["approach_offset"] if start == "offset" else 0.
    pose = np.array([-sc["entry_len"], sign*(-bias + rng.uniform(-.06, .06)), 0.])
    initial = pose.copy()
    scans, alignment = [], deque()
    radius = sc["cone_radius"]
    gap, wheel = car.gaps(cones, pose, radius)
    rows = []
    # Simulated tracking delay in samples, reset at every drive boundary.
    tracking = sc["aligned_tracking"] if start == "align" else sc
    pending = deque([0.] * tracking["delay_steps"])
    side = 1
    reason = "timeout"
    for step in range(240):
        if scene is not None:
            scene.draw(pose, car)
            cones = scene.observe()
        seen = detect(cones, pose, rng, sc)
        frame = dict(episode_id=2*seed+int(sign<0), ts_us=step*spec.period_us,
                     rear_pose_dr=[*pose[:2], math.degrees(pose[2])], cones_dr=seen.tolist())
        rows.append(frame)
        if start == "align" and step < spec.window:
            scans.append(seen - initial[:2])
            if step == spec.window-1:
                entry = approach(scans, sc, car)
                if entry is None:
                    reason = "ambiguous_entry"
                    break
                alignment, side = entry
        obs = stream.push_dr(**frame, heading_format=spec.heading_format)
        if side < 0 and obs.status == "ok":
            # Canonical left turn based only on the detected exit. The BEV
            # bounds must be symmetric for an exact lateral reflection.
            if cfg["sensor"]["y_min"] != -cfg["sensor"]["y_max"]:
                raise ValueError("Need symmetric lateral bounds for aligned tracking")
            obs.history = obs.history[..., ::-1].copy()
            obs.motion[:, 1:3] *= -1
        path = net.predict(obs)
        if gap <= 0:
            reason = "collision"
            break
        if sign*pose[1] >= sc["exit_len"] - 1.:
            reason = ("success" if abs(pose[0])+car.width/2 < sc["half_width"][0]
                      and abs(pose[2]-sign*math.pi/2) < math.radians(15) else "off_course")
            break
        if path is None and step >= spec.window-1:
            reason = "missing_history"
            break
        pending.append(side*tracking["pursuit_gain"]*pursuit(path) if path is not None else 0.)
        curvature = pending.popleft()
        if alignment:
            curvature = alignment.popleft()
        pose, body, wheels = car.step(pose, curvature, sc["speed"]*.1, cones, radius)
        gap, wheel = min(body, gap), min(wheels, wheel)
    return dict(seed=seed, direction="left" if sign==1 else "right", reason=reason,
                min_gap_m=gap, wheel_center_gap_m=wheel, frames=rows, cones=cones.tolist())
