"""Causal, in-memory preprocessing for unordered, already detected cone centres.

Each input frame uses one fixed vehicle reference point, metres, x forward and
y left. No raw point-cloud detection, steering labels or control interface.
"""
from collections import deque
from dataclasses import dataclass
from numbers import Integral
from typing import Optional

import numpy as np

from carroute.common.geometry import to_ego_frame
from carroute.perception.bev import rasterize_bev


def _pose(values):
    a = np.asarray(values, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected a finite planar pose [x_m, y_m, yaw_rad]")
    return a.copy()


def _transform(xy, pose):
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return xy @ [[c, s], [-s, c]] + [x, y]


def dr_pose(rear_pose_dr, *, heading_format):
    """Rear axle in a shared planar DR map. Canonical yaw is +X towards +Y."""
    pose = _pose(rear_pose_dr)
    if heading_format == "xy_rad":
        pass
    elif heading_format == "xy_deg":
        pose[2] = np.deg2rad(pose[2])
    elif heading_format == "compass_deg_enu":
        # Only for an east-north map with clockwise bearing from north.
        pose[2] = np.deg2rad(90. - pose[2])
    else:
        raise ValueError("Specify xy_rad, xy_deg or compass_deg_enu")
    return pose


def cone_xy(points, *, unit="m", y_right=False, source_pose=(0., 0., 0.)):
    """Convert level planar detections to the chosen vehicle reference frame.

    source_pose is the source origin and heading expressed in that frame,
    always in metres and radians. Only use identity for already aligned data.
    """
    if unit not in ("m", "mm"):
        raise ValueError("Specify m or mm")
    a = np.asarray(points, dtype=float)
    if a.shape == (0,):
        a = np.empty((0, 2))
    if a.ndim != 2 or a.shape[1] not in (2, 3) or not np.isfinite(a).all():
        raise ValueError("Expected finite N x 2 or N x 3 cone centres")
    xy = a[:, :2] * (0.001 if unit == "mm" else 1.)
    if y_right:
        xy[:, 1] *= -1
    return _transform(xy, _pose(source_pose))


@dataclass
class Observation:
    status: str
    ts_us: int
    points: np.ndarray  # current, in range, N x 2
    bev: Optional[np.ndarray]  # current only, 1 x H x W
    history: Optional[np.ndarray]  # T x 1 x H x W, oldest to newest
    offsets_us: tuple  # relative to current observation
    aligned: bool  # all history frames use the latest vehicle axes and origin
    motion: Optional[np.ndarray] = None  # T x 5, rear poses relative to this frame


class ConeStream:
    """One stream per drive. A discontinuity removes all temporal context.

    Without odometry, each frame retains its own local coordinates. With
    synchronized poses in a shared map, historical static cones are projected
    into the current vehicle frame. Frames are never blindly superimposed.
    """

    def __init__(self, sensor, *, window, max_gap_us):
        if any(not isinstance(n, Integral) or isinstance(n, bool) or n < 1
               for n in (window, max_gap_us, sensor["bev_h"], sensor["bev_w"])):
            raise ValueError("Expected positive integer window, gap and grid shape")
        self.shape = (sensor["bev_h"], sensor["bev_w"])
        self.lo = np.array([sensor["x_min"], sensor["y_min"]], dtype=float)
        self.hi = np.array([sensor["x_max"], sensor["y_max"]], dtype=float)
        if not np.isfinite([self.lo, self.hi]).all() or np.any(self.lo >= self.hi):
            raise ValueError("Expected finite increasing grid bounds")
        self.frames = deque(maxlen=int(window))
        self.max_gap = int(max_gap_us)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.last_ts = None
        self.episode = None

    def _grid(self, points):
        return rasterize_bev(points, self.shape, (self.lo[0], self.hi[0]),
                             (self.lo[1], self.hi[1]))

    def push(self, episode_id, ts_us, points, *, ego_pose=None):
        """Accept one timestamped set of ego-frame centres, with optional pose.

        Duplicate/late messages are ignored. Invalid or empty current detections
        cannot produce an observation from cached points.
        """
        return self._push(episode_id, ts_us, points, ego_pose, None, None)

    def push_dr(self, episode_id, ts_us, *, rear_pose_dr, cones_dr, heading_format,
                pose_ts_us=None):
        """Project DR-global cone centres directly into the current rear-axle frame.

        ts_us is the capture time. If pose_ts_us is omitted the caller guarantees
        synchronization. Use a fresh episode_id after a DR map reset.
        """
        if heading_format not in ("xy_rad", "xy_deg", "compass_deg_enu"):
            raise ValueError("An explicit DR heading convention is required")
        return self._push(episode_id, ts_us, cones_dr, rear_pose_dr, heading_format, pose_ts_us)

    def _push(self, episode_id, ts_us, points, ego_pose, heading_format, pose_ts_us):
        if any(not isinstance(v, Integral) or isinstance(v, bool) for v in (episode_id, ts_us)):
            raise ValueError("Expected integer episode_id and microsecond timestamp")
        ts_us = int(ts_us)
        if self.episode != episode_id:
            self.reset()
            self.episode = episode_id
        if self.last_ts is not None:
            if ts_us <= self.last_ts:
                return Observation("late", ts_us, np.empty((0, 2)), None, None, (), False)
            if ts_us - self.last_ts > self.max_gap:
                self.frames.clear()
        self.last_ts = ts_us
        if pose_ts_us is not None and (not isinstance(pose_ts_us, Integral)
                                       or isinstance(pose_ts_us, bool) or pose_ts_us != ts_us):
            self.frames.clear()
            return Observation("unsynced", ts_us, np.empty((0, 2)), None, None, (), False)
        try:
            xy = cone_xy(points)
            if heading_format is not None:
                pose = dr_pose(ego_pose, heading_format=heading_format)
                local = to_ego_frame(xy, pose[:2], pose[2])
            else:
                pose = _pose(ego_pose) if ego_pose is not None else None
                local = xy
        except (ValueError, TypeError, OverflowError):
            self.frames.clear()
            return Observation("invalid", ts_us, np.empty((0, 2)), None, None, (), False)
        inside = np.all((local >= self.lo) & (local <= self.hi), axis=1)
        current = local[inside]
        if not len(current):
            self.frames.clear()
            return Observation("empty" if not len(xy) else "outside", ts_us, current, None, None, (), False)
        if self.frames and (self.frames[-1][2] is None) != (pose is None):
            self.frames.clear()
        # Keep observed centres in the shared map without a local/world round trip.
        stored = xy[inside] if heading_format is not None else (
            _transform(current, pose) if pose is not None else current)
        self.frames.append((ts_us, stored, pose))
        grids = []
        for stamp, saved, _ in self.frames:
            frame = current if stamp == ts_us else saved
            if stamp != ts_us and pose is not None:
                frame = to_ego_frame(saved, pose[:2], pose[2])
            grids.append(self._grid(frame))
        stack = np.stack(grids)
        offsets = tuple(t - ts_us for t, _, _ in self.frames)
        motion = None
        if pose is not None:
            # Registration cancels ego motion in static scenes. Retain the path
            # and actual time offsets without assuming a fixed idle speed.
            poses = np.stack([p for _, _, p in self.frames])
            relative = to_ego_frame(poses[:, :2], pose[:2], pose[2])
            yaw = poses[:, 2] - pose[2]
            motion = np.column_stack((relative, np.sin(yaw), np.cos(yaw),
                                      np.asarray(offsets) * 1e-6)).astype(np.float32)
        return Observation("ok", ts_us, current.copy(), stack[-1], stack, offsets,
                           pose is not None, motion)
