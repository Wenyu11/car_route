"""Geometry of ordered, noisy cone rows. Coordinates in metres and radians."""
import math

import numpy as np

FEATURE_SCALE = (6, 6, 1)


def corner_pose(left, right):
    """Fit orthogonal legs from two ordered ego-frame cone rows.

    Each row includes one vertex, the first samples are on the inbound leg.
    No entry length, world pose or turn label is required.
    """
    rows = [np.asarray(edge, dtype=float) for edge in (left, right)]
    if min(map(len, rows)) < 9:
        raise ValueError("Both rows must include the approach, vertex and exit")
    axis = sum(row[4] - row[0] for row in rows)
    if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
        raise ValueError("Invalid approach axis")
    axis /= np.linalg.norm(axis)
    # Incoming segments are parallel to the first four, outgoing perpendicular.
    legs = []
    for row in rows:
        change = np.diff(row, axis=0)
        projected = change @ axis
        vertex = int(np.argmin(np.cumsum(0.5 * np.linalg.norm(change, axis=1) - projected))) + 1
        if not 2 <= vertex < len(row) - 2:
            raise ValueError("Missing right angle in cone row")
        legs.append((row[:vertex + 1], row[vertex:]))
    sign = 1 if np.cross(axis, sum(b[-1] - b[0] for _, b in legs)) > 0 else -1
    # Estimate common heading by least squares over all four lines.
    direction = np.zeros(2)
    for a, b in legs:
        for points, rotate in ((a, False), (b, True)):
            weights = np.arange(len(points)) - (len(points) - 1) / 2
            dx, dy = weights @ points
            direction += [sign * dy, -sign * dx] if rotate else [dx, dy]
    forward = direction / np.linalg.norm(direction)
    lateral = np.array([-forward[1], forward[0]])
    x = -np.mean([b.mean(0) @ forward for _, b in legs])
    y = -sign * np.mean([a.mean(0) @ lateral for a, _ in legs])
    yaw = -sign * math.atan2(forward[1], forward[0])
    return np.array([x, y, yaw]), sign


def features(pose):
    return np.asarray(pose, dtype=np.float32) / np.array(FEATURE_SCALE, np.float32)
