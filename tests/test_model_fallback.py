"""Tests for bounded, fail-closed model fallback behaviour."""

import json
import os
import unittest
from unittest.mock import patch

from libero_challenge.model_fallback import ModelFallback
from libero_challenge.model_fallback import model_plan, model_regions


OBSERVATION = {"images_jpeg_base64": {"agentview": "a", "robot0_eye_in_hand": "b"}}


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, prompt, images, **kwargs):
        self.calls.append((prompt, images, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class ModelFallbackTests(unittest.TestCase):
    def test_blank_configuration_stays_offline(self):
        with patch.dict(os.environ, {}, clear=True):
            fallback = ModelFallback({"model": {"name": "", "api_url": "", "api_key": ""},
                                      "agent": {"model_fallback": True}})
        self.assertFalse(fallback.available)
        self.assertIsNone(fallback.plan("place the bowl on the plate", OBSERVATION))

    def test_episode_and_round_budgets(self):
        fallback = ModelFallback({"agent": {"model_calls_per_task": 2,
                                            "model_calls_per_round": 3}})
        fallback.available = True
        fallback.errors = (ValueError,)
        fallback.client = FakeClient([
            json.dumps({"skills": [{"operation": "place_on", "source": {"kind": "bowl"},
                                    "target": {"kind": "plate"}}]}),
            json.dumps({"skills": [{"operation": "place_in", "source": {"kind": "soup"},
                                    "target": {"kind": "basket"}}]}),
            json.dumps({"skills": [{"operation": "place_on", "source": {"kind": "bowl"},
                                    "target": {"kind": "plate"}}]}),
        ])
        self.assertIsNotNone(fallback.plan("first", OBSERVATION))
        self.assertIsNotNone(fallback.plan("second", OBSERVATION))
        self.assertIsNone(fallback.plan("third", OBSERVATION))
        self.assertEqual(fallback.episode_calls, 2)
        self.assertEqual(fallback.round_calls, 2)
        fallback.reset()
        self.assertEqual(fallback.episode_calls, 0)
        self.assertEqual(fallback.round_calls, 2)
        self.assertIsNotNone(fallback.plan("after reset", OBSERVATION))
        self.assertIsNone(fallback.plan("round limit", OBSERVATION))
        self.assertEqual(fallback.round_calls, 3)

    def test_malformed_reply_is_rejected_without_raising(self):
        fallback = ModelFallback({"agent": {}})
        fallback.available = True
        fallback.errors = (ValueError,)
        fallback.client = FakeClient(["not json", "{}", "[]"])
        for _ in range(3):
            self.assertIsNone(fallback.plan("anything", OBSERVATION))
        self.assertEqual(fallback.episode_calls, 3)
        self.assertEqual(fallback.last_error, "ValueError")

    def test_missing_camera_does_not_spend_budget(self):
        fallback = ModelFallback({"agent": {}})
        fallback.available = True
        fallback.client = FakeClient(["{}"])
        self.assertIsNone(fallback.plan("anything", {"images_jpeg_base64": {"agentview": "a"}}))
        self.assertEqual(fallback.round_calls, 0)
        self.assertEqual(fallback.episode_calls, 0)

    def test_model_output_is_schema_checked(self):
        with self.assertRaises(ValueError):
            model_plan({"skills": [{"operation": "place_on", "source": {"kind": "bowl"},
                                    "target": {"kind": "plate"}, "action": [0] * 7}]})
        with self.assertRaises(ValueError):
            model_regions({"agentview": [-1, 0, 10, 10]})


if __name__ == "__main__":
    unittest.main()
