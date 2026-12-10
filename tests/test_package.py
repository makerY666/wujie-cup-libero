"""Release ZIP integrity, reproducibility and isolated Agent interface tests."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from scripts.package_agent import FILES, build, source_bytes


ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "outputs" / "agent-generalization-v3.zip"


class PackageTests(unittest.TestCase):
    def test_build_is_deterministic_and_matches_allowlist(self):
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first.zip"
            second = Path(temp) / "second.zip"
            digest1 = build(first)
            digest2 = build(second)
            self.assertEqual(digest1, digest2)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                self.assertEqual(set(archive.namelist()), set(FILES))
                self.assertEqual(len(archive.infolist()), len(FILES))
                for name in FILES:
                    self.assertEqual(archive.read(name), source_bytes(name))
                config = json.loads(archive.read("config.json"))
                self.assertEqual(set(config), {"model", "agent"})
                self.assertEqual(set(config["model"]), {"name", "api_url", "api_key"})
                self.assertFalse(any(config["model"].values()))

    def test_published_zip_matches_current_source_contents(self):
        self.assertTrue(PUBLISHED.is_file())
        manifest = json.loads((ROOT / "docs" / "submission" / "release-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(PUBLISHED.read_bytes()).hexdigest(),
                         manifest["package"]["sha256"])
        with tempfile.TemporaryDirectory() as temp:
            rebuilt = Path(temp) / "rebuilt.zip"
            build(rebuilt)
            with zipfile.ZipFile(PUBLISHED) as published, zipfile.ZipFile(rebuilt) as fresh:
                self.assertEqual(set(published.namelist()), set(fresh.namelist()))
                for name in FILES:
                    self.assertEqual(published.read(name), source_bytes(name))
                    self.assertEqual(fresh.read(name), source_bytes(name))

    def test_published_zip_limits_and_paths(self):
        self.assertLessEqual(PUBLISHED.stat().st_size, 20 * 1024**2)
        with zipfile.ZipFile(PUBLISHED) as archive:
            self.assertLessEqual(len(archive.infolist()), 256)
            self.assertLessEqual(sum(item.file_size for item in archive.infolist()), 64 * 1024**2)
            for item in archive.infolist():
                self.assertFalse(item.filename.startswith("/"))
                self.assertNotIn("..", Path(item.filename).parts)
                self.assertNotIn(item.filename, (".env", "robosuite.log"))
                self.assertFalse(item.filename.startswith(("outputs/", "tests/", "docs/")))

    def test_agent_runs_from_zip_with_only_public_inputs(self):
        script = r'''
import base64, json, sys
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from agent import Agent
from libero_challenge.jpeg import valid_action

def image(value):
    buffer = BytesIO()
    Image.fromarray(np.full((128, 128, 3), value, dtype=np.uint8)).save(buffer, "JPEG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")

observation = {
    "images_jpeg_base64": {"agentview": image(120), "robot0_eye_in_hand": image(80)},
    "eef_position": [0.0, 0.0, 1.17],
    "eef_quaternion": [0.0, 0.0, 0.0, 1.0],
    "gripper_position": [0.02, -0.02],
    "joint_position": [0.0] * 7,
    "step": 0,
    "last_action_valid": True,
    "control": {"format": "libero-osc-pose-7", "frequency_hz": 20,
                "gripper_close": 1, "gripper_open": -1},
}
config = json.loads((root / "config.json").read_text(encoding="utf-8"))
agent = Agent()
agent.configure(config)
agent.reset({"instruction": "pick up the black bowl from table center and place it on the plate",
             "suite": "libero_spatial", "task_name": "public", "max_steps": 600})
first = agent.act(observation)
agent.reset({"instruction": "pick up the alphabet soup and place it in the basket",
             "suite": "libero_object", "task_name": "public", "max_steps": 600})
second = agent.act(observation)
print(json.dumps({"first": first, "second": second,
                  "valid": valid_action(first) and valid_action(second),
                  "reset_steps": agent.policy.steps}))
'''
        with tempfile.TemporaryDirectory() as temp:
            extracted = Path(temp) / "agent"
            with zipfile.ZipFile(PUBLISHED) as archive:
                archive.extractall(extracted)
            result = subprocess.run(
                [sys.executable, "-I", "-c", script, str(extracted)],
                cwd=temp, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertTrue(payload["valid"])
            self.assertEqual(len(payload["first"]), 7)
            self.assertEqual(len(payload["second"]), 7)
            self.assertEqual(payload["reset_steps"], 1)


if __name__ == "__main__":
    unittest.main()
