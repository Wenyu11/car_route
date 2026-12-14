"""Evaluate the four-wheel model with observations from local or CARLA cone actors."""
from collections import deque
import math

import numpy as np

from carroute.common.geometry import to_ego_frame
from carroute.data.trajectory import TrajectorySpec
from carroute.scenarios.corner import layout, detect
from carroute.scenarios.four_wheel import CornerTracker, DT, initial_pose
from carroute.simulated.four_wheel import FourWheelSteering, Twist, WHEELS


def infer_side(points, initial, threshold=4.):
    local = to_ego_frame(points, initial[:2], initial[2])
    arm = local[np.abs(local[:, 1]) > threshold, 1]
    return int(np.sign(np.median(arm))) if len(arm) else 0


def run_four_wheel(cfg, net, seed, sign, scene=None, *, observe=detect):
    sc = cfg["scenario"]
    car = FourWheelSteering.from_config(cfg["vehicle"])
    spec = TrajectorySpec()
    stream = spec.stream(cfg["sensor"])
    rng = np.random.default_rng(seed+2000000)
    cones = layout(sc, seed, sign)
    if scene is not None:
        cones = scene.place(cones)
    pose, half, entry = initial_pose(sc, seed, rng)
    initial = pose.copy()
    state = Twist()
    scans = deque(maxlen=spec.window)
    tracker = None
    radius = sc["cone_radius"]
    gap, wheel = car.body.gaps(cones, pose, radius)
    rows = []
    reason = "timeout"
    for tick in range(500):
        if scene is not None:
            scene.draw(pose, car.body)
            cones = scene.observe()
        seen = observe(cones, pose, rng, sc)
        scans.append(seen)
        frame = dict(episode_id=2*seed+int(sign < 0), ts_us=tick*spec.period_us,
                     rear_pose_dr=[*pose[:2], math.degrees(pose[2])], cones_dr=seen.tolist())
        obs = stream.push_dr(**frame, heading_format=spec.heading_format)
        frame["wheel_deg"] = dict(zip(WHEELS, car.angles(state)))
        frame["min_gap_so_far_m"] = gap
        rows.append(frame)
        if gap <= 0:
            reason = "collision"
            break
        if sign*pose[1] >= sc["exit_len"]-1.:
            reason = ("success" if abs(pose[0])+car.body.width/2 < half
                      and abs(pose[2]-sign*math.pi/2) < math.radians(15) else "off_course")
            break
        target = Twist()
        if tick >= max(spec.window-1, sc["history_before_entry"]):
            path = net.predict(obs)
            if path is None:
                reason = "missing_history"
                break
            # The controller has no layout, seed, true direction or exact cone centres.
            points = np.vstack(scans)
            if tracker is None:
                side = infer_side(points, initial, max(4., max(sc["half_width"])+sc["start_jitter"]+.4))
                if not side:
                    reason = "ambiguous_entry"
                    break
                tracker = CornerTracker(car, sc, side, initial[2])
            target = tracker.command(pose, points, path)
            frame["predicted_xy"] = path.tolist()
        frame["target_deg"] = dict(zip(WHEELS, car.angles(target)))
        pose, state, swept = car.step(pose, state, target, sc["speed"], DT, cones, radius)
        gap = min(gap, swept)
        wheel = min(wheel, car.body.gaps(cones, pose, radius)[1])
    return dict(seed=seed, direction="left" if sign == 1 else "right", reason=reason,
                width_m=2*half, inner_length_m=entry-half, min_gap_m=gap,
                wheel_center_gap_m=wheel, frames=rows, cones=cones.tolist())
