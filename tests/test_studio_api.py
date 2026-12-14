"""Optional API integration tests. Run with python -m unittest tests.test_studio_api."""
import json
import time
import unittest
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from carroute.common.config import load_config
from carroute.studio.server import create_app
from carroute.studio.workspace import Workspace


class StudioTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config("configs/square.yaml")
        cfg["square"].update(demos=8, epochs=1, ppo_steps=16)
        cfg["square"]["ppo"].update(n_steps=16, n_epochs=1, batch_size=8)
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.ws = Workspace(cfg, self.directory.name)
        self.client = TestClient(create_app(self.ws, dist=None), base_url="http://127.0.0.1:8765")
        self.addCleanup(self.client.close)
        self.addCleanup(lambda: self.ws.stop(self.ws.active))
        self.headers = {"X-CarRoute": "studio"}

    def post(self, path, **kwargs):
        return self.client.post("/api/" + path, headers=self.headers, json=kwargs)

    def test_review(self):
        self.assertEqual(len(self.client.get("/api/episodes/demos").json()), 8)
        self.assertEqual(self.client.get("/api/episodes/invalid-ppo").status_code, 404)
        self.assertEqual(self.client.post("/api/sets", json={}).status_code, 403)
        response = self.client.get("/api/state", headers={"Origin": "https://unrelated.example"})
        self.assertEqual(response.status_code, 403)
        label = dict(seed=31415, mark="exclude", note="test")
        self.assertEqual(self.post("labels", source="wrong", **label).status_code, 400)
        self.assertEqual(self.post("labels", source=self.ws.source, **label).status_code, 200)
        for seeds in ([], [31415], [41415], [70000]):
            response = self.post("sets", source=self.ws.source, name="set", seeds=seeds)
            self.assertEqual(response.status_code, 400)
        self.assertEqual(self.post("train/unknown").status_code, 400)

    def test_training_job(self):
        version = self.post("sets", source=self.ws.source, name="run", seeds=[31421, 31416]).json()
        path = "train/" + version["id"]
        job = self.post(path).json()
        self.assertEqual(self.post(path).status_code, 400)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            state, = self.client.get("/api/jobs").json()
            if state["phase"] in ("done", "failed"):
                break
            time.sleep(.5)
        self.assertEqual(state["phase"], "done")
        out = self.ws.runs / job["id"]
        metrics = json.loads((out / "training.json").read_text(encoding="utf8"))
        self.assertEqual(metrics["selection"]["seeds"], [31416, 31421])
        self.assertEqual(metrics["samples"], version["samples"])
        rows = self.client.get("/api/episodes/" + job["id"] + "-ppo").json()
        self.assertEqual(len(rows), 64)
        self.assertEqual(sum(r["success"] for r in rows), metrics["ppo_success"])
        self.assertTrue(all(r["targets"] is None and r["seed"] >= 41415 for r in rows))

    def test_stop(self):
        version = self.ws.save("stop", [31416])
        job = self.post("train/" + version["id"]).json()
        state, = self.post("stop/" + job["id"]).json()
        self.assertEqual(state["phase"], "stopped")
        self.assertEqual(self.client.get("/api/episodes/" + job["id"] + "-bc").status_code, 404)
