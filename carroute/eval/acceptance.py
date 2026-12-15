"""Shared closed-loop statistics, release decisions and compact exports."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path

import numpy as np

from carroute.diagnostics import controls, signals


def implementation_digest():
    """跨 Windows/Linux 统一换行，只记录影响环境和判定的源码指纹。"""
    root = Path(__file__).resolve().parents[1]
    h = sha256()
    for folder in ("common", "data", "perception", "scenarios", "simulated", "eval"):
        for path in sorted((root / folder).rglob("*.py")):
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_text(encoding="utf-8-sig").encode())
    return h.hexdigest()


def environments(plan):
    return ("offline", "carla") if plan["mode"] == "both" else (plan["mode"],)


def required_count(plan):
    # 使用整数比较，防止 89.95% 显示成 90.0% 后被误判为通过。
    return (2 * plan["pairs"] * plan["threshold"] + 99) // 100


def expected_cases(plan):
    return {(seed, side) for seed in range(plan["seed"], plan["seed"] + plan["pairs"])
            for side in ("left", "right")}


def summarize(report):
    """统计以实际场次为准，忽略上游传入的汇总值。重复或缺失布局无法验收。"""
    episodes = report["episodes"]
    if not episodes:
        raise ValueError("评估记录为空")
    gaps = np.asarray([e["min_gap_m"] for e in episodes], dtype=float)
    if not np.isfinite(gaps).all():
        raise ValueError("无效的车身净距")
    reasons = Counter(e["reason"] for e in episodes)
    cases = [(e["seed"], e["direction"]) for e in episodes]
    pairs = defaultdict(list)
    for e in episodes:
        pairs[e["seed"]].append(int(e["reason"] == "success"))
    complete = (len(set(cases)) == len(cases) and
                set(cases) == {(s, d) for s in pairs for d in ("left", "right")})
    passed = reasons.pop("success", 0)
    stats = dict(passed=passed, total=len(episodes), failures=dict(reasons),
                 min_gap=float(gaps.min()), mean_gap=float(gaps.mean()),
                 median_gap=float(np.median(gaps)), p05_gap=float(np.quantile(gaps, .05)),
                 layout_count=len(pairs), complete_pairs=complete)
    for side in ("left", "right"):
        rows = [e for e in episodes if e["direction"] == side]
        stats[side] = [sum(e["reason"] == "success" for e in rows), len(rows)]
    if complete:
        # 每组两次转向相关。以独立布局为单位计算保守的双侧 95% Hoeffding 界。
        radius = math.sqrt(math.log(40) / (2 * len(pairs)))
        rate = passed / len(episodes)
        stats["layout_interval95"] = [max(0., rate-radius), min(1., rate+radius)]
    diagnostics = controls(report)
    if diagnostics:
        stats['controls'] = diagnostics
    plan = report.get("release")
    if plan:
        valid = complete and set(cases) == expected_cases(plan)
        stats["verdict"] = ("incomplete" if not valid else
                            "passed" if passed >= required_count(plan) else "failed")
    return stats


def release_verdict(plan, results):
    """各必选环境单独判定，禁止用已完成的一个环境替代另一个环境。"""
    verdicts = [results.get(mode, "incomplete") for mode in environments(plan)]
    if "incomplete" in verdicts:
        return "incomplete"
    return "passed" if all(v == "passed" for v in verdicts) else "failed"


def comparison_key(report):
    # 模型本身是对比变量。场景、实现、地图和采样必须一致，旧报告缺字段时拒绝比较。
    keys = ("site", "motion", "start", "vehicle", "scenario", "sensor", "sampling", "implementation")
    if any(k not in report for k in keys) or not report.get("sha256"):
        return None
    conditions = {k: report[k] for k in keys}
    conditions["cases"] = sorted((e["seed"], e["direction"]) for e in report["episodes"])
    return sha256(json.dumps(conditions, sort_keys=True, allow_nan=False).encode()).hexdigest()


def export_report(report, kind):
    """仅导出汇总与仿真场次，排除原始感知帧、工作区路径和实车行程。"""
    fields = ("seed", "direction", "reason", "min_gap_m", "wheel_center_gap_m", "width_m", "inner_length_m")
    rows = [{k: e.get(k) for k in fields} for e in report["episodes"]]
    if any(any("target_deg" in f for f in e.get("frames", [])) for e in report["episodes"]):
        for row, ep in zip(rows, report["episodes"]):
            row.update(signals(ep))
        fields = tuple(rows[0])
    if kind == "summary.json":
        keys = ("site", "motion", "start", "vehicle", "scenario", "sensor", "sampling", "implementation",
                "sha256", "architecture", "release", "run", "environment", "dataset", "created")
        return {**{k: report.get(k) for k in keys}, "format": "carroute-report-v1",
                "statistics": summarize(report), "comparison_key": comparison_key(report), "cases": rows}
    if kind != "cases.csv":
        raise ValueError("未知报告格式")
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow((*fields, "sha256", "environment", "threshold_percent", "planned_pairs"))
    plan = report.get("release") or {}
    for row in rows:
        writer.writerow((*row.values(), report.get("sha256"), "carla" if report.get("site") else "offline",
                         plan.get("threshold"), plan.get("pairs")))
    return buf.getvalue()
