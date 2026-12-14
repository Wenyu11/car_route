"""Independent arithmetic checks for the Studio and CLI report contract."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from carroute.common.config import load_config
from carroute.eval.acceptance import comparison_key, export_report, release_verdict, summarize
from carroute.studio.library import Library
from carroute.studio.workflow import Workflow
from carroute.train.trajectory import evaluate


PLAN = dict(mode="both", threshold=90, pairs=30, seed=97000)


def fixture(passed):
    rows = [dict(seed=97000+i//2, direction=("left", "right")[i % 2],
                 reason="success" if i < passed else "collision", min_gap_m=.1 if i < passed else -.05,
                 frames=[{}]) for i in range(60)]
    return dict(episodes=rows, release=PLAN, sha256="test", site=None, motion="kinematic", start="center",
                implementation="v1", vehicle={}, scenario={}, sensor={}, sampling={})


class Reports(unittest.TestCase):
    def test_boundary_and_missing(self):
        for passed, status in [(53, "failed"), (54, "passed"), (60, "passed")]:
            report = fixture(passed)
            self.assertEqual(summarize(report)["verdict"], status)
            rows = list(csv.DictReader(export_report(report, "cases.csv").splitlines()))
            summary = export_report(report, "summary.json")
            self.assertNotIn("frames", json.dumps(summary))
            stats = summary["statistics"]
            self.assertEqual(sum(r["reason"] == "success" for r in rows), stats["passed"])
            self.assertEqual(stats["layout_count"], 30)
            self.assertEqual(stats["failures"].get("collision", 0), 60-passed)
            self.assertAlmostEqual(stats["p05_gap"], np.quantile([float(r["min_gap_m"]) for r in rows], .05))
        report["episodes"].pop()
        self.assertEqual(summarize(report)["verdict"], "incomplete")
        report["episodes"].append(report["episodes"][0])
        self.assertEqual(summarize(report)["verdict"], "incomplete")
        self.assertEqual(release_verdict(PLAN, {"offline": "passed"}), "incomplete")
        self.assertEqual(release_verdict(PLAN, {"offline": "passed", "carla": "failed"}), "failed")

    def test_comparison(self):
        a, b = fixture(54), fixture(55)
        b["sha256"] = "other"
        b["episodes"].reverse()
        self.assertEqual(comparison_key(a), comparison_key(b))
        b["implementation"] = "v2"
        self.assertNotEqual(comparison_key(a), comparison_key(b))
        del b["sensor"]
        self.assertIsNone(comparison_key(b))

    def test_displacement_units(self):
        class Straight(torch.nn.Module):
            times = torch.zeros(2)

            def straight(self, motion):
                return torch.zeros((len(motion), 2, 2))

            def forward(self, bev, motion):
                return self.straight(motion)

        target = torch.tensor([[[0., 0.], [3., 4.]]])
        metrics = evaluate(Straight(), DataLoader(TensorDataset(target, target, target)), "mse")
        self.assertEqual(metrics["loss"], 6.25)
        self.assertEqual(metrics["network"]["ade_m"], 2.5)
        self.assertEqual(metrics["network"]["fde_m"], 5.)
        self.assertAlmostEqual(metrics["network"]["rmse_m"], np.sqrt(12.5), places=5)

    def test_two_environments_and_restart(self):
        cfg = load_config("configs/four_wheel.yaml")
        with TemporaryDirectory() as d:
            def load():
                return Workflow(Library(cfg, {}, Path(d)), 1, (), 2190)

            flow = load()
            def simulated(*args, **kwargs):
                carla = kwargs["host"] is not None
                report = fixture(53 if carla else 60)
                report.update(sha256=flow.models["baseline"]["sha256"],
                              site={"town": "Town10HD_Opt"} if carla else None)
                for row in report["episodes"]:
                    kwargs["on_episode"](row)
                return report

            # 同步执行任务以便精确覆盖两个环境的结论、记录恢复及报告丢失。
            with patch("carroute.studio.workflow.evaluate", side_effect=simulated), \
                    patch("carroute.studio.workflow.Thread.start", lambda thread: thread.run()):
                job = flow.start(model="baseline", test=PLAN, formal=True)
            self.assertEqual(job["status"], "done")
            self.assertEqual(job["verdict"], "failed")
            self.assertEqual(job["completed"], 120)
            self.assertEqual(len(job["reports"]), 2)
            flow.set_plan(dict(PLAN, threshold=80))
            restored = load()
            self.assertEqual(restored.release_plan["threshold"], 80)
            self.assertEqual(restored.job["verdict"], "failed")
            self.assertEqual(restored.job["test"]["threshold"], 90)
            restored.paths[job["report"]].unlink()
            self.assertEqual(load().job["verdict"], "incomplete")
