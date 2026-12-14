"""End-to-end local checks using synthetic drives only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from fastapi.testclient import TestClient
import torch

from carroute.common.config import load_config
from carroute.data.drives import load_drives
from carroute.studio.server import create_app


class Flow(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = load_config("configs/four_wheel.yaml")
        self.drives = load_drives(self.cfg, [], 2)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.connect()

    def connect(self):
        self.client = TestClient(create_app(self.cfg, self.drives, self.root, 1),
                                 base_url="http://127.0.0.1", headers={"X-CarRoute": "studio"})
        self.addCleanup(self.client.close)

    def post(self, url, **fields):
        return self.client.post("/api/"+url, json=fields)

    def state(self):
        return self.client.get("/api/state").json()

    def wait(self):
        for _ in range(300):
            state = self.state()
            if state["job"]["status"] != "running":
                self.assertEqual(state["job"]["status"], "done", state["job"])
                return state
            time.sleep(.15)
        self.fail("Studio job timed out")

    def test_import_quality_and_archive(self):
        rows = [dict(row, extra="discard") for row in self.drives["sim/1000"]]
        def upload():
            return self.client.post("/api/library/import",
                                    content="\n".join(json.dumps(r) for r in rows).encode())
        rows[1]["ts_us"] = 0
        self.assertEqual(upload().status_code, 400)
        self.assertEqual(len(self.state()["drives"]), 2)
        rows[1]["ts_us"] = 100000
        rows[1]["cones_dr"] = []
        self.assertEqual(upload().status_code, 200)
        self.assertEqual(upload().status_code, 400)
        self.assertEqual(self.state()["drives"][-1]["empty"], 1)
        self.assertEqual(self.post("library/edit", keys=["real/1000"], archived=True, note="test").status_code, 200)
        self.connect()
        self.assertTrue(self.state()["drives"][-1]["archived"])
        self.assertNotIn("extra", self.client.get("/api/drive?key=real/1000").json()["frames"][0])
        self.assertEqual(self.post("sets", train=["real/1000"], validation=["sim/1001"],
                                   fingerprint=self.state()["fingerprint"]).status_code, 400)
        self.post("library/edit", keys=["real/1000"], archived=False)
        self.assertEqual(self.state()["drives"][-1]["note"], "test")

    def test_profile_and_trial_recovery(self):
        original = self.state()
        recipe = json.loads(Path("configs/examples/4900-four.json").read_text(encoding="utf8"))
        key = self.post("recipes/prepare", **recipe).json()["id"]
        self.assertEqual(self.post("recipes/prepare", **recipe).json()["id"], key)
        self.assertEqual(self.post("profiles", **recipe["profile"]).status_code, 400)
        self.client.headers["X-CarRoute-Profile"] = key
        self.assertEqual(self.state()["drives"], [])
        trial = recipe["trial"]
        self.assertEqual(self.post("trial", **dict(trial, first=92000)).status_code, 400)
        job = self.post("trial", **trial).json()
        completed = self.wait()
        self.assertEqual(completed["models"][-1]["training"], trial["settings"])
        self.assertEqual(completed["reports"][-1]["total"], 2)
        self.connect()
        self.assertEqual(self.state()["drives"], original["drives"])
        self.assertEqual(self.post("evaluate/"+job["run"], **trial["test"]).status_code, 400)
        self.assertEqual(self.post("train/"+job["version"]).status_code, 400)
        self.client.headers["X-CarRoute-Profile"] = key
        self.assertEqual(self.state()["models"], completed["models"])
        bad = self.post("sets", fingerprint=completed["fingerprint"],
                        train=["sim/2005"], validation=["sim/2001"]).json()["id"]
        self.assertEqual(self.post("train/"+bad, initialize_from=job["run"]).status_code, 400)
        self.assertEqual(self.post("train/"+job["version"], initialize_from=job["run"]).status_code, 200)
        fine = self.wait()["models"][-1]
        self.assertEqual(fine["parent"]["sha256"], completed["models"][-1]["sha256"])
        self.assertEqual(self.post("evaluate/"+fine["id"], mode="offline", pairs=1, seed=2000).status_code, 400)

    def test_impossible_demo_rejected(self):
        self.client.headers["X-CarRoute-Profile"] = "front"
        self.assertEqual(self.post("trial", count=4).status_code, 400)
        self.assertEqual(self.state()["drives"], [])
        self.assertEqual(self.state()["jobs"], [])

    def test_three_way_fit_and_isolation(self):
        import csv
        from xml.etree import ElementTree
        self.assertEqual(self.post("trial", first=3200, count=10, three_way=True, epochs=2,
                                   settings=dict(architecture="pooled_mlp_v1")).status_code, 200)
        state = self.wait()
        job = state["job"]
        metrics = job["metrics"]
        self.assertEqual([metrics[k+"_drives"] for k in ("train", "validation", "test")], [8, 1, 1])
        self.assertEqual(len(metrics["test"]["network"]["by_step_m"]), 20)
        self.assertEqual(job["validation_losses"], [r["validation_loss"] for r in metrics["history"]])
        key = job["model"]
        url = f"/api/models/{key}/"
        rows = list(csv.DictReader(self.client.get(url+"history.csv").text.splitlines()))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["test_loss"], "")
        self.assertEqual(float(rows[1]["test_loss"]), metrics["test"]["loss"])
        ElementTree.fromstring(self.client.get(url+"fit.svg").content)
        self.assertEqual(self.client.get(url+"fit.svg?profile=wide").status_code, 404)
        self.assertEqual(self.client.get(url+"run.json").status_code, 404)
        self.assertEqual(self.post("evaluate/"+key, mode="offline", pairs=1, seed=3209).status_code, 400)
        args = dict(fingerprint=state["fingerprint"], train=["sim/3200"], validation=["sim/3208"])
        self.assertEqual(self.post("sets", **args, holdout=["sim/3208"]).status_code, 400)
        bad = self.post("sets", **args, holdout=["sim/3202"]).json()["id"]
        self.assertEqual(self.post("train/"+bad, initialize_from=key,
                                   settings=dict(architecture="pooled_mlp_v1")).status_code, 400)
        self.connect()
        self.assertEqual(self.state()["versions"][job["version"]]["holdout"], ["sim/3209"])
        self.assertEqual(self.client.get(url+"fit.svg").status_code, 200)

    def test_extensions_and_contracts(self):
        contract = self.client.get("/api/contracts").json()
        self.assertEqual(contract["version"], 1)
        self.assertIn("pooled_mlp_v1", contract["architectures"])
        self.assertIn("short_range_corner_v1", contract["scenarios"])
        self.assertEqual(contract["recipe"]["properties"]["format"]["const"], "carroute-trial-v1")
        recipe = json.loads(Path("configs/examples/4900-short-mlp.json").read_text(encoding="utf8"))
        settings = recipe["trial"]["settings"]
        for change in ({"architecture": "unknown"}, {"learnings_rate": 1.}):
            bad = dict(recipe, trial=dict(recipe["trial"], settings=dict(settings, **change)))
            self.assertEqual(self.post("recipes/prepare", **bad).status_code, 422)
        key = self.post("recipes/prepare", **recipe).json()["id"]
        self.client.headers["X-CarRoute-Profile"] = key
        job = self.post("trial", **recipe["trial"]).json()
        result = self.wait()
        model = result["models"][-1]
        self.assertEqual(model["architecture"], "pooled_mlp_v1")
        self.assertEqual(result["scenario"]["kind"], "short_range_corner_v1")
        self.assertEqual(self.post("train/"+job["version"], initialize_from=model["id"]).status_code, 400)
        replay = result["drives"][-1]["key"]
        self.assertEqual(self.post("library/rebuild", key=replay).status_code, 200)
        self.connect()
        self.client.headers["X-CarRoute-Profile"] = key
        self.assertEqual(self.state()["models"][-1], model)
        self.assertEqual(self.post("predict/"+model["id"], key="sim/2000").status_code, 200)

    def test_version_train_evaluate_feedback(self):
        before = self.state()
        version = self.post("sets", name="baseline split", fingerprint=before["fingerprint"],
                            train=["sim/1000"], validation=["sim/1001"]).json()["id"]
        self.assertEqual(self.post("library/generate", first=1002, count=1).status_code, 200)
        self.assertNotEqual(before["fingerprint"], self.state()["fingerprint"])
        self.connect()
        plan = dict(mode="offline", seed=96000, pairs=1)
        self.assertEqual(self.post("train/"+version, test=dict(plan, seed=1001)).status_code, 400)
        started = self.post("train/"+version, name="test", epochs=1, test=plan).json()
        state = self.wait()
        self.assertEqual(state["job"]["run"], started["run"])
        self.assertEqual(state["reports"][-1]["total"], 2)
        self.assertEqual(state["models"][-1]["metrics"]["train_drives"], 1)
        self.assertEqual(len(state["job"]["losses"]), 1)
        key = state["drives"][-2]["key"]
        self.assertEqual(self.post("library/rebuild", key=key).status_code, 200)
        self.assertEqual(self.post("library/rebuild", key=key).status_code, 400)
        self.post("prefer/"+started["run"])
        self.connect()
        saved = self.state()
        self.assertEqual(saved["preferred"], started["run"])
        self.assertEqual(saved["reports"], state["reports"])
        self.assertEqual(saved["models"][-1]["sha256"], state["models"][-1]["sha256"])
        example = self.client.get("/api/drive?key=sim/96000@left").json()["frames"]
        trace = self.client.get("/api/drive?key="+key).json()["frames"]
        self.assertEqual(example[0]["rear_pose_dr"], trace[0]["rear_pose_dr"])
        self.assertNotIn("wheel_deg", example[0])
        self.assertEqual(self.post("evaluate/"+started["run"], **plan).status_code, 200)
        self.assertEqual(len(self.wait()["reports"]), 2)
