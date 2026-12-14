"""Run after building studio/dist and installing requirements-studio.txt."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from carroute.common.config import load_config
from carroute.data.drives import load_drives
from carroute.scenarios.corner import synthetic
from carroute.studio.server import create_app


class LocalReview(unittest.TestCase):
    def test_review(self):
        cfg = load_config()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            sample = root / "dummy.jsonl"
            rows = list(synthetic(cfg["scenario"], 1000))
            sample.write_text("\n".join(json.dumps(r) for r in rows))
            drives = load_drives(cfg, [sample], 2)
            app = create_app(cfg, drives, root, epochs=1)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                state = client.get("/api/state").json()
                self.assertEqual([r["source"] for r in state["drives"]], ["sim", "sim", "real"])
                self.assertEqual(client.get("/api/drive?key=real/1000").json()["frames"], rows)
                split = dict(fingerprint=state["fingerprint"], train=["sim/1001"], validation=["real/1000"])
                headers = {"X-CarRoute": "studio"}
                self.assertEqual(client.post("/api/sets", json=split).status_code, 403)
                wrong = dict(split, validation=split["train"])
                self.assertEqual(client.post("/api/sets", json=wrong, headers=headers).status_code, 400)
                saved = client.post("/api/sets", json=split, headers=headers).json()["id"]
                normalized = dict(split, holdout=[])
                self.assertEqual(client.get("/api/state").json()["versions"][saved], normalized)
                other = client.post("/api/sets", json=normalized, headers=headers).json()["id"]
                self.assertEqual(client.get("/api/state").json()["versions"][other], normalized)
                path = app.state.workflow.library.manifest(state["fingerprint"], saved)
                path.write_text(json.dumps(split), encoding="utf8")
                restored = create_app(cfg, drives, root, epochs=1)
                self.assertEqual(restored.state.workflow.library.versions[saved], normalized)
                self.assertNotIn("holdout", json.loads(path.read_text(encoding="utf8")))
                self.assertEqual(client.get("/dummy.jsonl").status_code, 404)
