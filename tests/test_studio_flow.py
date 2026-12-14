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
