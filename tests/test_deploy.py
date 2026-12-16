"""Offline-only deployment tests using seeded networks and synthetic observations."""

from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import torch

from carroute.common.config import load_config
from carroute.data.trajectory import TrajectorySpec
from carroute.deploy import available
from carroute.deploy.contract import ARCH
from carroute.deploy.export import SDK_FILES, examples, package
from carroute.deploy.replay import check
from carroute.deploy.runtime import ConeReplay, OnnxSteering, digest
from carroute.eval.report import load_controller
from carroute.model.steering import SteeringCNN
from carroute.studio.contracts import Recipe
from carroute.studio.server import create_app


@unittest.skipUnless(available(), "Install requirements-deploy.txt to run ONNX deployment tests")
class Deployment(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.cfg = load_config("configs/four_wheel.yaml")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def weights(self, cfg):
        path = self.folder / ("front.npz" if cfg["vehicle"].get("front_only") else "trajectory.npz")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(321)
            SteeringCNN(cfg, TrajectorySpec()).eval().save(path)
        return path

    def test_replay_both_modes(self):
        doc = Recipe.model_validate_json(Path("configs/examples/5380-front-wide.json").read_bytes())
        for cfg in (self.cfg, doc.profile.build(self.cfg)):
            with self.subTest(front=cfg["vehicle"].get("front_only", False)):
                weight = self.weights(cfg)
                state = torch.get_rng_state()
                raw = package(weight)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                folder = self.folder / "bundle"
                with ZipFile(BytesIO(raw)) as archive:
                    self.assertSetEqual(set(archive.namelist()), set(SDK_FILES) | {
                        "manifest.json", "steering.onnx", "replay.json"})
                    archive.extractall(folder)
                model = folder / "steering.onnx"
                meta = json.loads((folder / "manifest.json").read_bytes())
                self.assertEqual(meta["source_sha256"], digest(weight.read_bytes()))
                self.assertEqual(meta["onnx_sha256"], digest(model.read_bytes()))
                self.assertEqual(meta["contract"]["wheels"], ["FL", "FR", "RL", "RR"])
                report = check(folder)
                self.assertEqual((report["frames"], report["predictions"]), (46, 30))
                if exe := os.environ.get("CARROUTE_REPLAY"):
                    result = subprocess.check_output([exe, str(folder), "cpu"])
                    self.assertEqual(json.loads(result)["predictions"], 30)
                stream = ConeReplay(load_controller(cfg, model))
                rows = iter(examples())
                for _ in range(3):
                    self.assertIsNone(stream.push(**next(rows))["target_deg"])
                frame = next(rows)
                target = stream.push(**frame)["target_deg"]
                self.assertEqual(len(target), 4)
                if cfg["vehicle"].get("front_only"):
                    self.assertEqual(target[2:], [0.0, 0.0])
                self.assertEqual(stream.push(**frame)["status"], "late")
                invalid = stream.push(**dict(next(rows), cones_dr=[[np.nan, 2]]))
                self.assertEqual(invalid["status"], "invalid")
                self.assertIsNone(invalid["target_deg"])
                self.assertEqual(stream.push(**next(rows))["status"], "warming_up")
                wrong = deepcopy(cfg)
                wrong["vehicle"]["width"] += 0.01
                with self.assertRaises(ValueError):
                    load_controller(wrong, model)
                with patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
                    for provider in ("cuda", "tensorrt"):
                        with self.assertRaises(ValueError):
                            OnnxSteering.open(folder, provider=provider)
                model.write_bytes(model.read_bytes() + b"changed")
                with self.assertRaises(ValueError):
                    OnnxSteering.open(folder)
                if exe:
                    self.assertNotEqual(subprocess.run([exe, str(folder)], capture_output=True).returncode, 0)

    def test_studio_export(self):
        app = create_app(self.cfg, {}, self.folder, 1)
        flow = app.state.workflow
        weight = self.weights(flow.cfg)
        (weight.parent / "run.json").write_text(json.dumps({"training": {"architecture": ARCH}}))
        flow.register("sample", "Demo", weight, {}, None, "")
        route = "/api/models/sample/export/"
        with TestClient(app, base_url="http://127.0.0.1") as client:
            self.assertEqual(client.post(route + "zip").status_code, 403)
            client.headers.update({"X-CarRoute": "studio"})
            self.assertTrue(client.get("/api/state").json()["deployment"]["available"])
            self.assertEqual(client.post(route + "plan").status_code, 404)
            self.assertEqual(client.post("/api/models/missing/export/zip").status_code, 404)
            flow.models["sample"]["architecture"] = "rear_xy_v1"
            self.assertEqual(client.post(route + "onnx").status_code, 400)
            flow.models["sample"]["architecture"] = ARCH
            archive = client.post(route + "zip")
            self.assertEqual(archive.status_code, 200)
            model = client.post(route + "onnx")
            self.assertEqual(model.status_code, 200)
            with ZipFile(BytesIO(archive.content)) as payload:
                self.assertEqual(payload.read("steering.onnx"), model.content)
            weight.write_bytes(b"changed")
            self.assertEqual(client.post(route + "zip").status_code, 400)
