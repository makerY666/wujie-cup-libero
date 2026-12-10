"""Tests for the exact public observation and action contract."""

import base64
from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from libero_challenge.jpeg import (CAMERAS, CONTROL, decode_views, public_observation,
                                   read_pose, valid_action)


def raw_observation(offset=0):
    raw = {}
    for index, camera in enumerate(CAMERAS):
        raw[camera + "_image"] = np.full((128, 128, 3), 40 + index * 60 + offset,
                                         dtype=np.uint8)
    raw.update({
        "robot0_eef_pos": np.array([.1, .2, 1.0]),
        "robot0_eef_quat": np.array([0., 0., 0., 1.]),
        "robot0_gripper_qpos": np.array([.02, -.02]),
        "robot0_joint_pos": np.zeros(7),
    })
    return raw


class JpegContractTests(unittest.TestCase):
    def test_public_observation_roundtrip(self):
        raw = raw_observation()
        public = public_observation(raw, 7, False)
        self.assertEqual(set(public["images_jpeg_base64"]), set(CAMERAS))
        self.assertEqual(public["step"], 7)
        self.assertIs(public["last_action_valid"], False)
        self.assertEqual(public["control"], CONTROL)
        views = decode_views(public)
        self.assertEqual(set(views), set(CAMERAS))
        for camera in CAMERAS:
            expected = raw[camera + "_image"][::-1]
            error = np.abs(views[camera].astype(int) - expected.astype(int)).mean()
            self.assertLess(error, 2.0)

    def test_wrong_image_size_is_rejected(self):
        raw = raw_observation()
        raw["agentview_image"] = np.zeros((64, 64, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            public_observation(raw, 0)

    def test_decode_rejects_bad_payloads(self):
        good = public_observation(raw_observation(), 0)
        cases = []
        missing = dict(good)
        missing["images_jpeg_base64"] = {}
        cases.append(missing)
        for payload in ("not-base64", base64.b64encode(b"not a jpeg").decode(),
                        base64.b64encode(b"").decode()):
            value = dict(good)
            value["images_jpeg_base64"] = dict(good["images_jpeg_base64"], agentview=payload)
            cases.append(value)
        png = BytesIO()
        Image.new("RGB", (128, 128), "white").save(png, "PNG")
        value = dict(good)
        value["images_jpeg_base64"] = dict(good["images_jpeg_base64"],
                                           agentview=base64.b64encode(png.getvalue()).decode())
        cases.append(value)
        for index, value in enumerate(cases):
            with self.subTest(index=index):
                views = decode_views(value)
                if index == 0:
                    self.assertEqual(views, {})
                else:
                    self.assertNotIn("agentview", views)
                    self.assertIn("robot0_eye_in_hand", views)

    def test_pose_validation(self):
        observation = public_observation(raw_observation(), 0)
        position, quaternion, aperture = read_pose(observation)
        np.testing.assert_allclose(position, [.1, .2, 1.0])
        np.testing.assert_allclose(quaternion, [0., 0., 0., 1.])
        self.assertAlmostEqual(aperture, .04)
        bad = dict(observation, eef_quaternion=[0., 0., 0., 0.])
        with self.assertRaises(ValueError):
            read_pose(bad)
        bad = dict(observation, eef_position=[0., float("nan"), 1.])
        with self.assertRaises(ValueError):
            read_pose(bad)

    def test_action_validation(self):
        self.assertTrue(valid_action([0., 0., 0., 0., 0., 0., -1.]))
        self.assertTrue(valid_action([1, -1, 0, 0, 0, 0, 1]))
        for action in ([0.] * 6, [0.] * 8, [0.] * 6 + [1.01], [0.] * 6 + [float("nan")],
                       [0.] * 6 + [True], (0.,) * 7):
            with self.subTest(action=action):
                self.assertFalse(valid_action(action))


if __name__ == "__main__":
    unittest.main()
