"""Non-confidential V2 extension and simulation contract tests."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from carroute.common.config import load_config
from carroute.data.trajectory import TrajectorySpec
from carroute.eval.report import load_controller
from carroute.feasibility import candidates, search
from carroute.model.steering import SteeringCNN
from carroute.scenarios.registry import rollout
from carroute.simulated.four_wheel import Twist
from carroute.studio.contracts import Recipe, Training
from carroute.train.algorithms import Pipeline
from carroute.train.dagger import Recovery
from carroute.train.steering import labelled


class V2(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = load_config("configs/four_wheel.yaml")

    def test_order_minimum_and_grid(self):
        cfg = deepcopy(self.cfg)
        grid = list(candidates(cfg, 0.1, 0.2, 0.2))
        self.assertEqual(len(grid), 9)
        self.assertEqual([x["delta"] for x in grid[:3]], [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]])
        self.assertEqual(grid[-1]["width"], [4.95, 5.18])
        self.assertEqual(grid[-1]["inner_length"], [4.8, 5.5])

        def fake(item, seed, side, jitter):
            s = item["scenario"]
            gap = 0.12 if 2 * min(s["half_width"]) >= 4.85 else 0.02
            return dict(reason="success", direction="左转", min_gap=gap)

        with patch("carroute.feasibility._trial", side_effect=fake):
            result = search(cfg, length_limit=0.2, width_limit=0.2)
            self.assertEqual(result["boundary"]["delta"], [0, 0])
            self.assertEqual(result["recommended"]["delta"], [0, 0.1])
            self.assertEqual(result["recommended"]["count"], 44)
            self.assertIsNone(search(cfg, margin=0.9, width_limit=0, length_limit=0)["recommended"])
            self.assertTrue(search(cfg, stopped=lambda: True)["cancelled"])
        self.assertEqual(cfg, self.cfg)

    def test_steering_contract(self):
        torch.manual_seed(71)
        for recipe in ("5380-front-wide", "4900-short-fit", "5380-four-fit"):
            doc = Recipe.model_validate_json(Path("configs/examples/" + recipe + ".json").read_bytes())
            cfg = doc.profile.build(self.cfg)
            model = SteeringCNN(cfg, TrajectorySpec())
            out = model.head(torch.randn(100, len(model.head.vertices)) * 5)
            for angles in out:
                twist = model.car.from_angles(angles.numpy())
                self.assertTrue(np.allclose(model.car.angles(twist), angles))
                if doc.profile.mode == "front":
                    self.assertEqual(angles[2:].tolist(), [0.0, 0.0])
            bev = torch.rand((2, 4, 1, 96, 96))
            motion = torch.zeros((2, 4, 5))
            prev = torch.zeros((2, 4))
            pred = model(bev, motion, prev)
            pred.square().mean().backward()
            self.assertTrue(torch.isfinite(model.policy[-1].weight.grad).all())
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "angles.npz"
                model.eval().save(path)
                clone = load_controller(cfg, path)
                torch.testing.assert_close(model(bev, motion, prev), clone(bev, motion, prev))
                wrong = deepcopy(cfg)
                wrong["vehicle"]["width"] += 0.01
                with self.assertRaises(ValueError):
                    load_controller(wrong, path)
            with patch("carroute.eval.four_wheel.CornerTracker", side_effect=AssertionError):
                ep = rollout(cfg, model.eval(), 12345, 1)
            self.assertNotIn("predicted_xy", ep["frames"][4])
            for f, g in zip(ep["frames"], ep["frames"][1:]):
                for k, v in g["wheel_deg"].items():
                    self.assertLessEqual(abs(v - f["wheel_deg"][k]), 3.0000001)

    def test_synchronous_targets_and_recovery(self):
        rows, labels = labelled(self.cfg, "sim/3000")
        self.assertEqual(len(rows), len(labels) + 1)
        self.assertEqual(labels[0]["previous_target_deg"], [0.0] * 4)
        for old, new in zip(labels, labels[1:]):
            self.assertEqual(old["expert_target_deg"], new["previous_target_deg"])
        self.assertTrue(any(x["wheel_deg"] != x["expert_target_deg"] for x in labels))
        with self.assertRaises(ValueError):
            labelled(self.cfg, "real/3000")
        from carroute.scenarios.corner import layout, dimensions

        cones = layout(self.cfg["scenario"], 3000, 1)
        half, _, entry = dimensions(self.cfg["scenario"], 3000)
        origin = np.array([-entry, 0.01, 0.0])
        paths = Recovery(self.cfg, 1).correct(origin, Twist(), cones, half)
        self.assertIsNotNone(paths)
        self.assertAlmostEqual(paths[1][0][0], -entry + 0.15, places=3)
        self.assertTrue(paths[1][-1][1] >= 10)

    def test_plan_guards(self):
        settings = Training().model_dump()
        for target, method in (("steering", "ppo"), ("trajectory", "bc_ppo"), ("planning", "bc")):
            with self.assertRaises(ValueError):
                Pipeline(target=target, method=method)
        for members in (["sim/40000@left"], ["sim/97000"], ["real/3000"]):
            with self.assertRaises(ValueError):
                Pipeline(target="steering", method="bc_dagger").preflight(
                    self.cfg, settings, None, members, None
                )
        with self.assertRaises(ValueError):
            Pipeline(method="dagger").preflight(self.cfg, settings, None, [], None)
        for path in Path("configs/examples").glob("*.json"):
            doc = Recipe.model_validate_json(path.read_bytes())
            self.assertEqual(doc.profile.name, json.loads(path.read_bytes())["profile"]["name"])

    def test_diagnostics_and_reserved_splits(self):
        from carroute.diagnostics import controls
        from carroute.eval.benchmark import check_seeds
        from carroute.eval.acceptance import export_report
        from carroute.simulated.four_wheel import WHEELS

        for data in (
            dict(extra_seeds=[97012]),
            dict(parent=dict(lineage=dict(train=["sim/97001@right"]))),
            dict(selection=dict(validation=["sim/97029"])),
        ):
            with self.assertRaises(ValueError):
                check_seeds(data, 97000, 30)
            check_seeds(data, 98000, 30)
        frames = [
            dict(
                wheel_deg=dict.fromkeys(WHEELS, i * 3.0),
                target_deg=dict.fromkeys(WHEELS, i * 25.0),
                inference_ms=2.0,
            )
            for i in range(2)
        ]
        frames[1]["decision"] = dict(locked=True, geometric=False)
        ep = dict(seed=23, direction="left", frames=frames, reason="success", min_gap_m=0.2)
        report = dict(episodes=[ep], vehicle=self.cfg["vehicle"])
        stats = controls(report)
        self.assertEqual(stats["max_wheel_rate_deg_s"], 30.0)
        self.assertEqual(stats["near_lock_rate"], 0.5)
        self.assertEqual(stats["limit_violations"], 0)
        self.assertEqual(stats["changed"], 1)
        self.assertEqual(stats["inference_p95_ms"], 2.0)
        frames[1]["wheel_deg"]["FL"] = 3.1
        self.assertEqual(controls(report)["limit_violations"], 1)
        self.assertIn("onset", export_report(report, "cases.csv"))
        self.assertNotIn("frames", export_report(report, "summary.json")["cases"][0])

    def test_restored_stages_and_dagger_only(self):
        from carroute.studio.workflow import Workflow
        from carroute.studio.library import Library
        from carroute.data.drives import load_drives
        import time

        def wait(flow):
            for _ in range(1200):
                if flow.job["status"] != "running":
                    self.assertEqual(flow.job["status"], "done", flow.job)
                    return flow.job
                time.sleep(0.1)
            self.fail("Timed out")

        with TemporaryDirectory() as folder:
            drives = load_drives(self.cfg, [], 4, 3200)
            library = Library(self.cfg, drives, Path(folder))
            version = library.save(
                dict(
                    fingerprint=library.digest,
                    train=list(drives)[:2],
                    validation=list(drives)[2:3],
                    holdout=list(drives)[3:],
                ),
                "V2",
            )
            flow = Workflow(library, 1, [], None)
            dag = dict(rounds=1, epochs=1, pairs=1, first=42500)
            opts = dict(version=version["id"], settings=Training().model_dump(), epochs=1)
            flow.start(**opts, pipeline=Pipeline(method="bc_dagger", dagger=dag).model_dump())
            job = wait(flow)
            first = job["stages"][0]["id"]
            flow = Workflow(library, 1, [], None)
            self.assertIn(first, flow.models)
            self.assertEqual(flow.models[job["model"]]["parent"]["id"], first)
            self.assertIn("sim/42500", flow.lineage(job["model"])["train"])
            self.assertNotIn("sim/42500", flow.lineage(first)["train"])
            with self.assertRaises(ValueError):
                flow.start(
                    **opts,
                    initialize_from=job["model"],
                    pipeline=Pipeline(method="dagger", dagger=dag).model_dump(),
                )
            flow.start(
                **opts, initialize_from=first, pipeline=Pipeline(method="dagger", dagger=dag).model_dump()
            )
            second = wait(flow)
            self.assertEqual(second["sha256"], job["sha256"])
