"""Offline DAgger. The learner never sees the clean layout or requested turn sign."""

import math
from typing import Protocol

import numpy as np

from carroute.common.geometry import to_ego_frame
from carroute.eval.four_wheel import episode
from carroute.scenarios.four_wheel import DT, profiles
from carroute.scenarios.registry import resolve
from carroute.simulated.four_wheel import FourWheelSteering, Twist, clearances


class ExpertPolicy(Protocol):
    def correct(self, pose, state, cones, half): ...


class Recovery:
    """Search straight lead / hold / release from the *visited* state.

    Use a cheap sampled ranking and then verify the winning branch using
    substep swept gaps. Never teleport the learner back to the nominal line.
    """

    def __init__(self, cfg, sign):
        self.sc = cfg["scenario"]
        self.car = FourWheelSteering.from_config(cfg["vehicle"])
        self.sign = sign

    def correct(self, pose, state, cones, half):
        sc, car, side = self.sc, self.car, self.sign
        speed, radius = sc["speed"], sc["cone_radius"]
        remaining = math.pi / 2 - side * pose[2]
        choices = []
        for scale in (1.0, 0.92):
            lock, releases, _ = profiles(car, speed, side, scale)
            rise = max(abs(a) / max(l.rate_deg_s, 0.01) for a, l in zip(car.angles(lock), car.limits)) / DT
            current = state.yaw / lock.yaw
            duration = max(0, round(remaining / (speed * DT * abs(lock.yaw)) - 0.5 * rise * current))
            if abs(state.yaw) < 1e-6 and remaining > 1.5:
                duration = int(releases[len(releases) // 2])
            delays = range(13) if remaining > 1.5 and abs(current) < 0.01 else (0,)
            # Translate a common prefix when starting straight.
            for steps in sorted(
                {max(0, duration + i) for i in (-2, 0, 2)} | ({0} if duration < 9 else set())
            ):
                p, s = pose.copy(), state
                track = [p]
                for i in range(min(499, steps + int(rise) + int(sc["exit_len"] / (speed * DT)) + 6)):
                    p, s, _ = car.step(p, s, lock if i < steps else Twist(), speed, DT)
                    track.append(p)
                    if side * p[1] >= sc["exit_len"]:
                        break
                if side * p[1] < sc["exit_len"] or abs(p[2] - side * math.pi / 2) >= math.radians(15):
                    continue
                routes = np.asarray(track)[None, :, :] + (
                    np.array(delays)[:, None, None]
                    * speed
                    * DT
                    * np.array([math.cos(pose[2]), math.sin(pose[2]), 0.0])
                )
                gaps = clearances(car.body, routes[:, ::3], cones, radius).min(axis=1)
                for delay, gap, route in zip(delays, gaps, routes):
                    if gap > 0 and abs(route[-1, 0]) + car.body.width / 2 < half:
                        choices.append((gap - 35 * (p[2] - side * math.pi / 2) ** 2, delay, steps, lock))
        for _, delay, steps, lock in sorted(choices, reverse=True):
            p, s, path = pose.copy(), state, []

            def command(i):
                return lock if delay <= i < delay + steps else Twist()

            for i in range(500):
                p, s, gap = car.step(p, s, command(i), speed, DT, cones, radius)
                if gap <= 0:
                    break
                path.append(p[:2].tolist())
                if side * p[1] >= sc["exit_len"]:
                    if abs(p[0]) + car.body.width / 2 < half and abs(
                        p[2] - side * math.pi / 2
                    ) < math.radians(15):
                        return command(0), path
                    break
        return None


def collect_round(cfg, net, first, pairs, beta, seed, check, progress):
    data, replay = [], []
    stats = dict(queries=0, unavailable=0, interventions=0, collected=0, passed=0, total=2 * pairs)
    rng = np.random.default_rng(seed)
    direct = hasattr(net, "request")
    for layout in range(first, first + pairs):
        for sign in (1, -1):
            check()
            expert = Recovery(cfg, sign)
            points = []

            def query(obs, pose, state, target, previous, cones, rows, half, tracker):
                tick = len(rows) - 1
                if tick % 12 != 3:
                    return target
                check()
                stats["queries"] += 1
                answer = expert.correct(pose, state, cones, half)
                if answer is None or (not direct and len(answer[1]) < 20):
                    stats["unavailable"] += 1
                    return target
                teach, path = answer
                angles = expert.car.angles(teach)
                inputs = (obs.history.astype(np.uint8).copy(), obs.motion.copy())
                if direct:
                    data.append((*inputs, np.float32(previous), np.float32(angles)))
                else:
                    xy = to_ego_frame(np.asarray(path[:20]), pose[:2], pose[2]).astype(np.float32)
                    data.append((*inputs, xy))
                mix = bool(rng.random() < beta)
                stats["interventions"] += int(mix)
                points.append(
                    dict(
                        tick=tick,
                        teacher=angles,
                        learner=expert.car.angles(target),
                        previous=previous.tolist(),
                        path=path,
                        mixed=mix,
                        predicted=rows[-1].get("predicted_xy"),
                    )
                )
                if mix and tracker is not None:
                    # Synchronize the geometric policy's phase with the applied command.
                    if teach.yaw:
                        tracker.elapsed = max(tracker.elapsed, 1)
                        tracker.released = False
                    elif not target.yaw or tracker.elapsed > 1:
                        tracker.released = tracker.elapsed > 1
                    else:
                        tracker.elapsed = 0
                return teach if mix else target

            gen = episode(cfg, net, layout, sign, None, resolve(cfg).observe, query)
            try:
                features = next(gen)
                while True:
                    features = gen.send(bool(features[1]))
            except StopIteration as done:
                ep = done.value
            stats["passed"] += int(ep["reason"] == "success")
            stats["collected"] = len(data)
            # Wall-clock measurements are not part of a reproducible label.
            for frame in ep["frames"]:
                frame.pop("inference_ms", None)
            replay.append(
                dict(
                    seed=layout,
                    direction=ep["direction"],
                    reason=ep["reason"],
                    frames=ep["frames"],
                    cones=ep["cones"],
                    points=points,
                )
            )
            progress(len(replay), 2 * pairs)
    return data, replay, stats
