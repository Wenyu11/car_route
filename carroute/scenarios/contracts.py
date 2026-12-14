"""V1 paired, mirrored scenario API. All lengths are in metres, timestamps in us."""
from collections.abc import Iterable
import math
from typing import Protocol, TypedDict

import numpy as np

from carroute.data.trajectory import TrajectorySpec
from carroute.perception.cone_stream import Observation, dr_pose
from carroute.simulated.four_wheel import WHEELS


class Frame(TypedDict):
    episode_id: int
    ts_us: int
    rear_pose_dr: list[float]
    cones_dr: list[list[float]]


class Episode(TypedDict):
    seed: int
    direction: str
    reason: str
    min_gap_m: float
    wheel_center_gap_m: float
    frames: list[Frame]
    cones: list[list[float]]


class Predictor(Protocol):
    def predict(self, observation: Observation) -> np.ndarray | None: ...


class Scene(Protocol):
    def place(self, cones: np.ndarray) -> np.ndarray: ...
    def observe(self) -> np.ndarray: ...
    def draw(self, pose, body) -> None: ...


class Scenario(Protocol):
    kind: str
    title: str

    def expert(self, cfg: dict, seed: int, *, replay_side: int | None) -> Iterable[Frame]: ...

    def rollout(self, cfg: dict, net: Predictor, seed: int, sign: int, scene: Scene | None) -> Episode: ...


REASONS = {"success", "collision", "off_course", "timeout", "missing_history", "ambiguous_entry"}


def _points(values, *, empty=False, count=None):
    points = np.asarray(values, dtype=float)
    if empty and points.shape == (0,):
        return
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or (count is not None and len(points) != count) or not np.isfinite(points).all()):
        raise ValueError("Expected finite XY points in metres")


def check_frames(frames, episode_id, *, replay=False):
    """Reject a partial or malformed synthetic drive before publishing any of it."""
    spec = TrajectorySpec()
    if not frames or (not replay and len(frames) < spec.window + spec.steps):
        raise ValueError("Missing simulation frames or insufficient expert history")
    for i, row in enumerate(frames):
        if (not isinstance(row, dict) or not Frame.__required_keys__ <= row.keys()
                or type(row["episode_id"]) is not int or row["episode_id"] != episode_id
                or type(row["ts_us"]) is not int or row["ts_us"] != i * spec.period_us):
            raise ValueError("Expected one synchronized 10 Hz simulation drive")
        dr_pose(row["rear_pose_dr"], heading_format=spec.heading_format)
        _points(row["cones_dr"], empty=True)
        if not replay and row.keys() != Frame.__required_keys__:
            raise ValueError("Expert training frames must contain only DR and cone observations")
        if "predicted_xy" in row:
            _points(row["predicted_xy"], count=spec.steps)
        for key in ("wheel_deg", "target_deg"):
            if key in row and (not isinstance(row[key], dict) or set(row[key]) != set(WHEELS)
                               or not all(math.isfinite(v) for v in row[key].values())):
                raise ValueError("Expected four finite actual or requested wheel angles")


def check_episode(ep, seed, sign):
    if (not isinstance(ep, dict) or not Episode.__required_keys__ <= ep.keys()
            or ep["seed"] != seed or ep["direction"] != ("left" if sign == 1 else "right")
            or ep["reason"] not in REASONS
            or not all(math.isfinite(ep[k]) for k in ("min_gap_m", "wheel_center_gap_m"))
            or (ep["reason"] == "success" and ep["min_gap_m"] <= 0)):
        raise ValueError("Invalid closed-loop result or nonpositive clearance declared successful")
    _points(ep["cones"])
    check_frames(ep["frames"], 2*seed + int(sign < 0), replay=True)
    return ep
