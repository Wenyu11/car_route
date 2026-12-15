"""Finite set of feasible steering schedules for a single, strict 90 degree corner."""
from functools import lru_cache
import math

import numpy as np

from carroute.common.geometry import to_ego_frame
from carroute.scenarios.corner import dimensions, layout, detect
from carroute.simulated.four_wheel import FourWheelSteering, Twist, clearances

DT = .1  # one scan
HORIZON = 20


@lru_cache(maxsize=32)
def profiles(car, speed, side, scale=1.):
    """Roll out full countersteer, then unwind around the predicted 90-degree stop."""
    lock = Twist(*(x*scale for x in car.lock(side)))

    def ramp(start, goal):
        state = start
        pose = np.zeros(3)
        for ticks in range(1, 241):
            pose, state, _ = car.step(pose, state, goal, speed, DT)
            if state == goal:
                return ticks, pose[2]
        raise ValueError("Actuator response too slow for a corner")

    rise, a = ramp(Twist(), lock)
    fall, b = ramp(lock, Twist())
    steady = (side*math.pi/2 - a - b)/(speed*DT*lock.yaw)
    if steady < 0:
        raise ValueError("Full-lock profile cannot unwind within 90 degrees at this speed")
    releases = np.arange(max(rise, rise+round(steady)-2), rise+round(steady)+3)
    ticks = int(releases[-1]+fall+HORIZON)
    paths = np.zeros((len(releases), ticks+1, 3))
    for path, release in zip(paths, releases):
        state = Twist()
        for i in range(ticks):
            target = lock if i < release else Twist()
            path[i+1], state, _ = car.step(path[i], state, target, speed, DT)
    return lock, releases, paths


class CornerTracker:
    """Replan turn onset and release from detected cones, DR pose and network forecasts."""

    def __init__(self, car, sc, side, initial_heading, scale=1.):
        self.car = car
        self.speed = sc["speed"]
        self.radius = sc["cone_radius"]
        self.weight = sc["prediction_weight"]
        self.goal = initial_heading + side*math.pi/2
        self.lock, self.releases, self.paths = profiles(car, self.speed, side, scale)
        self.elapsed = 0
        self.released = False

    def command(self, pose, points, predicted):
        decisions = self.decisions(pose, points, predicted)
        try:
            features = next(decisions)
            decisions.send(bool(features[1]))
        except StopIteration as result:
            return result.value

    def decisions(self, pose, points, predicted):
        if predicted is not None and (predicted.shape != (HORIZON, 2) or not np.isfinite(predicted).all()):
            raise ValueError("Invalid neural trajectory")
        if self.released:
            return Twist()
        if self.elapsed >= self.releases[-1]:
            self.released = True
            return Twist()
        if 0 < self.elapsed < self.releases[0]:
            # All remaining feasible schedules have the same next command.
            self.elapsed += 1
            return self.lock
        if not self.elapsed:
            # Score candidate straight leads before beginning the turn.
            delays = np.arange(1 + math.ceil(1.8/(DT*self.speed)))
            path = self.paths[len(self.paths)//2]
            t = np.arange(len(path)+delays[-1])[None, :] - delays[:, None]
            trials = path[np.clip(t, 0, len(path)-1)]
            trials[:, :, 0] += np.minimum(t, 0)*DT*self.speed + delays[:, None]*DT*self.speed
            apply_lock = delays == 0
        else:
            # Already at full lock. Rebase the remaining schedules on measured DR.
            future = self.paths[self.releases >= self.elapsed, self.elapsed:]
            apply_lock = self.releases[self.releases >= self.elapsed] > self.elapsed
            trials = future - future[:, :1]
            a = future[0, 0, 2]
            c, s = math.cos(a), math.sin(a)
            trials[:, :, :2] = trials[:, :, :2] @ np.array([[c, -s], [s, c]])
        local = to_ego_frame(points, pose[:2], pose[2])
        gaps = clearances(self.car.body, trials[:, ::2], local, self.radius).min(axis=1)
        error = trials[:, -1, 2] + pose[2] - self.goal
        score = gaps - 35*error**2
        if predicted is not None:
            residual = trials[:, 1:HORIZON+1, :2]-predicted
            score -= self.weight*np.mean(np.linalg.norm(residual, axis=2), axis=1)
        command = bool(apply_lock[np.argmax(score)])
        if apply_lock.any() and not apply_lock.all():
            # Only two actions differ on this tick. Show the best feasible
            # continuation of each to the policy, using noisy observations only.
            features = [float(self.elapsed > 0), float(command), float(self.elapsed/100)]
            for action in (False, True):
                idx = int(np.argmax(np.where(apply_lock == action, score, -np.inf)))
                features += [float(gaps[idx]), float(error[idx]), float(score[idx])]
            command = yield np.asarray(features, dtype=np.float32)
        if not command:
            self.released = self.elapsed > 0
            return Twist()
        self.elapsed += 1
        return self.lock


def initial_pose(sc, seed, rng):
    half, _, entry = dimensions(sc, seed)
    warmup = sc["history_before_entry"]
    if (type(warmup) is not int or warmup < 0 or not 0 < sc["speed"] < math.inf
            or not 0 <= sc["prediction_weight"] < math.inf):
        raise ValueError("Invalid four-wheel scenario settings")
    jitter = sc["start_jitter"]
    return np.array([-entry-warmup*DT*sc["speed"], sc.get("fixed_start_y", rng.uniform(-jitter, jitter)), 0.]), half, entry


def demonstration(cfg, episode, *, replay_side=None, observe=detect, trace=None, scale=1.):
    """Expert uses clean simulated geometry only here. The network sees noisy DR scans."""
    sc = cfg["scenario"]
    car = FourWheelSteering.from_config(cfg["vehicle"])
    # Regenerate the evaluation start and layout, but follow a clean expert path.
    rng = np.random.default_rng(episode + (2000000 if replay_side else 1000000))
    side = replay_side or (1 if episode % 2 == 0 else -1)
    cones = layout(sc, episode, side)
    pose, half, _ = initial_pose(sc, episode, rng)
    controller = CornerTracker(car, sc, side, pose[2], scale)
    state = Twist()
    for tick in range(500):
        seen = observe(cones, pose, rng, sc)
        yield dict(episode_id=episode, ts_us=tick*100000,
                   rear_pose_dr=[*pose[:2], math.degrees(pose[2])], cones_dr=seen.tolist())
        if side*pose[1] >= sc["exit_len"]:
            if abs(pose[0])+car.body.width/2 >= half or abs(pose[2]-controller.goal) > math.radians(15):
                raise ValueError(f"Off-course expert drive {episode}")
            return
        target = (controller.command(pose, cones, None)
                  if tick >= sc["history_before_entry"] else Twist())
        before = state
        pose, state, gap = car.step(pose, state, target, sc["speed"], DT, cones, sc["cone_radius"])
        if trace is not None:
            trace(before, target, pose, gap)
        if gap <= 0:
            raise ValueError(f"Collision in expert drive {episode}, check speed and steering limits")
    raise ValueError(f"Incomplete expert drive {episode}")
