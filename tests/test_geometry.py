from __future__ import annotations

import math
import unittest

import numpy as np

from eyetracker.vision.geometry import (
    clamp,
    eye_aspect_ratio,
    normalize_vector,
    normalized_to_pixels,
    padded_bounding_box,
    rotation_matrix_to_euler_degrees,
)


class GeometryTests(unittest.TestCase):
    def test_clamp(self) -> None:
        self.assertEqual(clamp(-1.0, 0.0, 1.0), 0.0)
        self.assertEqual(clamp(0.4, 0.0, 1.0), 0.4)
        self.assertEqual(clamp(2.0, 0.0, 1.0), 1.0)

    def test_normalized_landmarks_to_pixels_preserves_depth(self) -> None:
        landmarks = np.asarray([[0.5, 0.25, -0.1], [1.0, 1.0, 0.2]])
        pixels = normalized_to_pixels(landmarks, 1920, 1080)
        np.testing.assert_allclose(pixels, [[960.0, 270.0, -0.1], [1920.0, 1080.0, 0.2]])

    def test_padded_box_is_clamped_to_image(self) -> None:
        points = np.asarray([[2.0, 3.0], [20.0, 15.0]])
        self.assertEqual(padded_bounding_box(points, (100, 50), 0.5), (0, 0, 29, 21))

    def test_eye_aspect_ratio(self) -> None:
        eye = np.asarray([[0.0, 0.0], [2.0, -1.0], [4.0, -1.0], [6.0, 0.0], [4.0, 1.0], [2.0, 1.0]])
        self.assertAlmostEqual(eye_aspect_ratio(eye), 1.0 / 3.0)

    def test_normalize_vector(self) -> None:
        result = normalize_vector(np.asarray([3.0, 4.0, 0.0]))
        np.testing.assert_allclose(result, [0.6, 0.8, 0.0])
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0)

    def test_rotation_matrix_to_euler_identity(self) -> None:
        yaw, pitch, roll = rotation_matrix_to_euler_degrees(np.eye(3))
        self.assertAlmostEqual(yaw, 0.0)
        self.assertAlmostEqual(pitch, 0.0)
        self.assertAlmostEqual(roll, 0.0)

    def test_rotation_matrix_to_euler_yaw(self) -> None:
        radians = math.radians(30.0)
        matrix = np.asarray(
            [
                [math.cos(radians), 0.0, math.sin(radians)],
                [0.0, 1.0, 0.0],
                [-math.sin(radians), 0.0, math.cos(radians)],
            ]
        )
        yaw, pitch, roll = rotation_matrix_to_euler_degrees(matrix)
        self.assertAlmostEqual(yaw, 30.0, places=6)
        self.assertAlmostEqual(pitch, 0.0, places=6)
        self.assertAlmostEqual(roll, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
