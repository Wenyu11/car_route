"""Offline rear-axle trajectory targets for synchronized cone and DR logs."""
from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from carroute.common.geometry import to_ego_frame
from carroute.perception.cone_stream import ConeStream, dr_pose


@dataclass(frozen=True)
class TrajectorySpec:
    window: int = 4
    period_us: int = 100000
    steps: int = 20
    max_gap_us: int = 150000
    heading_format: str = "xy_deg"

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in
               (self.window, self.period_us, self.steps, self.max_gap_us)):
            raise ValueError("Expected positive integer sampling parameters")
        if self.window < 2 or self.max_gap_us < self.period_us:
            raise ValueError("Need two history frames and a gap limit covering one period")

    def stream(self, sensor):
        return ConeStream(sensor, window=self.window, max_gap_us=self.max_gap_us)

    @property
    def offsets(self):
        return np.arange(1, self.steps + 1, dtype=np.int64) * self.period_us


@dataclass
class TrajectoryExample:
    episode_id: int
    ts_us: int
    bev_history: np.ndarray
    motion: np.ndarray
    future_xy: np.ndarray


def examples(rows, sensor, spec):
    """Yield causal windows with delayed labels; rows are ordered by drive/time.

    Every row contains the DR rear pose at the cone measurement timestamp. The
    model input is frozen before future positions arrive. Missing future cone
    detections cannot change a label when the corresponding pose is valid.
    """
    stream = spec.stream(sensor)
    pending = deque()
    poses = deque()
    episode = previous = None
    completed = set()
    offsets = spec.offsets
    for row in rows:
        ep, ts = row["episode_id"], row["ts_us"]
        if any(not isinstance(v, Integral) or isinstance(v, bool) for v in (ep, ts)):
            raise ValueError("Expected integer episode id and microseconds")
        ts = int(ts)
        if ep != episode:
            if ep in completed:
                raise ValueError("Keep each drive contiguous and give it a unique id")
            completed.add(ep)
            episode, previous = ep, None
            pending.clear()
            poses.clear()
            stream.reset()
        if previous is not None:
            if ts <= previous:
                raise ValueError("Duplicate or out-of-order timestamp in drive")
            if ts - previous > spec.max_gap_us:
                pending.clear()
                poses.clear()
        previous = ts
        obs = stream.push_dr(ep, ts, rear_pose_dr=row["rear_pose_dr"], cones_dr=row["cones_dr"],
                             pose_ts_us=row.get("pose_ts_us"), heading_format=spec.heading_format)
        if obs.status in ("invalid", "unsynced"):
            pending.clear()
            poses.clear()
            continue
        pose = dr_pose(row["rear_pose_dr"], heading_format=spec.heading_format)
        poses.append((ts, pose))
        if obs.status == "ok" and len(obs.history) == spec.window:
            pending.append((ts, pose, obs.history.astype(np.uint8), obs.motion))
        while pending and ts - pending[0][0] >= offsets[-1]:
            anchor, origin, bev, motion = pending.popleft()
            # Interpolate only within a continuous segment, on actual timestamps.
            times = np.asarray([t - anchor for t, _ in poses])
            xy = np.asarray([p[:2] for _, p in poses])
            future = np.column_stack([np.interp(offsets, times, axis) for axis in xy.T])
            target = to_ego_frame(future, origin[:2], origin[2]).astype(np.float32)
            yield TrajectoryExample(int(ep), anchor, bev, motion, target)
        while poses and (not pending or poses[0][0] < pending[0][0]):
            poses.popleft()
