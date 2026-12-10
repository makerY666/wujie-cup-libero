"""Tests for NumPy-only camera and quaternion geometry."""

import unittest

import numpy as np

from libero_challenge.rgb_geometry import (Camera, downward, quaternion_matrix,
                                           quaternion_product, rotation_error,
                                           triangulate, wrist_camera)


class GeometryTests(unittest.TestCase):
    def test_quaternion_identity_and_rotation(self):
        identity = np.array([0., 0., 0., 1.])
        np.testing.assert_allclose(quaternion_matrix(identity), np.eye(3))
        quarter = downward(np.pi / 2)
        matrix = quaternion_matrix(quarter)
        np.testing.assert_allclose(matrix @ [1., 0., 0.], [0., 1., 0.], atol=1e-12)
        squared = quaternion_product(quarter, quarter)
        self.assertAlmostEqual(abs(float(squared @ identity)), 1.0, places=12)
        np.testing.assert_allclose(quaternion_matrix(squared), np.eye(3), atol=1e-12)

    def test_rotation_error_is_zero_for_equal_orientation(self):
        target = downward(.4)
        np.testing.assert_allclose(rotation_error(target, target), np.zeros(3), atol=1e-12)

    def test_project_plane_roundtrip(self):
        camera = Camera(np.array([0., 0., 1.]), np.eye(3), 75., 128)
        world = np.array([.12, -.08, .0])
        pixel = camera.project(world)
        recovered = camera.plane(pixel, 0.)
        np.testing.assert_allclose(recovered, world, atol=1e-10)

    def test_triangulation(self):
        first = Camera(np.array([-.1, 0., 1.]), np.eye(3), 75., 128)
        second = Camera(np.array([.1, 0., 1.]), np.eye(3), 75., 128)
        point = np.array([0., .05, .2])
        recovered = triangulate(first, first.project(point), second, second.project(point))
        self.assertIsNotNone(recovered)
        np.testing.assert_allclose(recovered, point, atol=1e-8)

    def test_wrist_camera_is_finite(self):
        camera = wrist_camera(np.array([.1, .2, 1.]), downward(.3))
        self.assertTrue(np.isfinite(camera.position).all())
        self.assertTrue(np.isfinite(camera.rotation).all())
        self.assertGreater(camera.focal, 0.)


if __name__ == "__main__":
    unittest.main()
