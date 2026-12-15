"""Bounded, ordered search over translations of a strict-corner parameter box."""

from copy import deepcopy
from collections import OrderedDict
from itertools import product
from threading import Event, Lock, Thread
from uuid import uuid4

from carroute.scenarios.corner import layout
from carroute.scenarios.four_wheel import demonstration, initial_pose
from carroute.simulated.four_wheel import FourWheelSteering
import numpy as np


def candidates(cfg, step, length_limit, width_limit):
    """Integer ticks avoid inconsistent tie-breaking at .05 m precision."""
    sc = cfg["scenario"]
    nl = int((min(length_limit, 30 - sc["inner_length"][1]) + 1e-9) / step)
    nw = int((min(width_limit, 15 - 2 * sc["half_width"][1]) + 1e-9) / step)
    for cost in range(nl + nw + 1):
        for w in range(max(0, cost - nl), min(nw, cost) + 1):
            dl, dw = round((cost - w) * step, 6), round(w * step, 6)
            width = [round(2 * x + dw, 8) for x in sc["half_width"]]
            if width[1] < 2 * sc["exit_len"]:
                yield dict(
                    inner_length=[round(x + dl, 8) for x in sc["inner_length"]], width=width, delta=[dl, dw]
                )


def _trial(cfg, seed, side, jitter):
    sc = cfg["scenario"]
    rng = np.random.default_rng(seed + 2000000)
    start, _, _ = initial_pose(sc, seed, rng)
    pose = start.tolist()
    path = [pose]
    gaps = []

    def capture(state, target, p, gap):
        path.append(p.tolist())
        gaps.append(gap)

    try:
        # The clean expert never uses simulated detections. Keep its steering,
        # swept collision check and exit check identical to demonstration().
        for _ in demonstration(
            cfg, seed, replay_side=side, trace=capture, observe=lambda *a: np.empty((0, 2))
        ):
            pass
        reason = "success"
    except ValueError as exc:
        reason = "collision" if "Collision" in str(exc) else "off_course"
    worst = int(np.argmin(gaps)) if gaps else 0
    return dict(
        seed=seed,
        direction="左转" if side == 1 else "右转",
        offset=pose[1],
        reason=reason,
        min_gap=min(gaps, default=0.0),
        path=path,
        danger=worst,
        cones=layout(sc, seed, side).tolist(),
    )


def search(
    cfg,
    margin=0.1,
    step=0.1,
    length_limit=4.0,
    width_limit=4.0,
    progress=lambda i, n: None,
    stopped=lambda: False,
):
    if (
        step not in (0.05, 0.1)
        or not 0 <= margin <= 1
        or not all(0 <= x <= 10 for x in (length_limit, width_limit))
    ):
        raise ValueError("搜索范围或步长无效")
    car = FourWheelSteering.from_config(cfg["vehicle"])
    options = list(candidates(cfg, step, length_limit, width_limit))
    initial = cfg["scenario"]
    jitter = initial["start_jitter"]
    cache = OrderedDict()
    result = dict(
        original=None,
        boundary=None,
        recommended=None,
        checked=0,
        total=len(options),
        margin=margin,
        step=step,
        radius=initial["cone_radius"],
        failures={},
        body=[car.body.length, car.body.width, car.body.offset],
    )
    for i, option in enumerate(options, 1):
        progress(i, len(options))
        result["checked"] = i
        worst, count = None, 0
        # Until the first feasible boundary is found we must also test candidates
        # whose positive gap is below the requested margin.
        valid = True
        limits = list(product(option["inner_length"], option["width"], [-jitter, 0.0, jitter]))
        cases = [(l, w, j, 92000) for l, w, j in limits] + [(None, None, None, 92100 + k) for k in range(10)]
        for (length, width, offset, seed), side in product(cases, (-1, 1)):
            if stopped():
                return {**result, "cancelled": True}
            fixed = length is not None
            key = (length, width, offset, side)
            if fixed and key in cache:
                case = cache[key]
            else:
                sample = deepcopy(cfg)
                sc = sample["scenario"]
                sc.update(
                    inner_length=[length] * 2 if fixed else option["inner_length"],
                    half_width=[width / 2] * 2 if fixed else [w / 2 for w in option["width"]],
                    start_jitter=jitter if not fixed else 0.0,
                )
                sc["entry_len"] = max(sc["inner_length"]) + max(sc["half_width"])
                if fixed:
                    sc["fixed_start_y"] = offset
                case = _trial(sample, seed, side, jitter)
                if fixed:
                    cache[key] = case
                    # Each entry carries a complete path. Bound memory on fine grids.
                    if len(cache) > 512:
                        cache.popitem(last=False)
            count += 1
            if worst is None or case["min_gap"] < worst["min_gap"]:
                worst = case
            if (
                case["reason"] != "success"
                or case["min_gap"] <= 0
                or (result["boundary"] and case["min_gap"] < margin)
            ):
                reason = (
                    case["direction"]
                    + " · "
                    + dict(collision="碰桶", off_course="无法驶出", success="净距不足")[case["reason"]]
                )
                result["failures"][reason] = result["failures"].get(reason, 0) + 1
                valid = False
                break
        data = dict(**option, worst=worst, count=count)
        if i == 1:
            result["original"] = data
        if valid:
            if not result["boundary"]:
                result["boundary"] = data
            if worst["min_gap"] >= margin:
                result["recommended"] = data
                break
    return result


class SearchQueue:
    """One local CPU search, no workspace writes. Old request IDs cannot cancel new ones."""

    def __init__(self):
        self.lock = Lock()
        self.state = {}
        self.stop = Event()

    def start(self, cfg, options):
        with self.lock:
            if self.state.get("status") == "running":
                self.stop.set()
            key = uuid4().hex
            self.state = dict(id=key, status="running", checked=0, total=0)
            self.stop = Event()
            Thread(target=self.run, args=(cfg, options, self.state, self.stop), daemon=True).start()
            return dict(self.state)

    def run(self, cfg, options, state, stop):
        try:
            data = search(
                cfg, **options, stopped=stop.is_set, progress=lambda i, n: state.update(checked=i, total=n)
            )
            state.update(result=data, status="cancelled" if stop.is_set() else "done")
        except (ValueError, ArithmeticError) as exc:
            state.update(status="failed", error=str(exc))
        except Exception:
            import logging

            logging.exception("Corner search failed")
            state.update(status="failed", error="搜索失败，请检查工作台日志")

    def get(self, key, cancel=False):
        with self.lock:
            if key != self.state.get("id"):
                return dict(status="cancelled")
            if cancel:
                self.stop.set()
            return dict(self.state)
