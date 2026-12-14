"""Analytic checks of the geometry underlying the experimental manipulation."""

import unittest

import numpy as np

from Helpers.camera_parallax_geometry import CameraParallaxGeometry as Geometry


class CameraParallaxGeometryTests(unittest.TestCase):
    def setUp(self):
        self.intrinsics = Geometry.buildIntrinsics(160, 120, 70)
        self.depth = np.full((120, 160), 3.0, dtype=np.float32)

    def testMatchedReferenceAndRotationsAcrossBaselines(self):
        rotationOnly = Geometry.buildCameraPoses([1, 1.5, 2], 40, -5, 0)
        translated = Geometry.buildCameraPoses([1, 1.5, 2], 40, -5, 0.5)
        np.testing.assert_array_equal(rotationOnly[0], translated[0])
        np.testing.assert_array_equal(rotationOnly[:, :3, :3], translated[:, :3, :3])
        np.testing.assert_array_equal(rotationOnly[:, :3, 3], np.tile([1, 1.5, 2], (10, 1)))
        self.assertAlmostEqual(np.linalg.norm(translated[-1, :3, 3] - translated[0, :3, 3]), 0.5)
        for pose in translated:
            np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1)

    def testRotationOnlyHasZeroTriangulationAngle(self):
        # A world plane Z=3 viewed by a CV camera rotated around Y.
        angle = np.deg2rad(10)
        rotatedPose = np.eye(4)
        rotatedPose[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
        rows, columns = np.indices(self.depth.shape)
        rays = np.stack(((columns-self.intrinsics[0, 2])/self.intrinsics[0, 0],
                         (rows-self.intrinsics[1, 2])/self.intrinsics[1, 1], np.ones_like(rows)), axis=-1)
        rotatedDepth = 3 / (rays @ rotatedPose[:3, :3].T)[:, :, 2]
        mask, metrics = Geometry.measureReferenceVisibility(self.depth, rotatedDepth, self.intrinsics,
                                                            np.eye(4), rotatedPose)
        self.assertGreater(metrics["referenceVisibleFraction"], 0.7)
        self.assertLess(metrics["referenceVisibleFraction"], 1)
        self.assertEqual(metrics["triangulationAngleDegreesMedian"], 0)
        self.assertGreater(mask.sum(), 0)

    def testTranslationProducesAnalyticParallax(self):
        pose = np.eye(4)
        pose[0, 3] = 0.3
        _, metrics = Geometry.measureReferenceVisibility(self.depth, self.depth, self.intrinsics,
                                                         np.eye(4), pose)
        self.assertGreater(metrics["triangulationAngleDegreesMedian"], 4)
        self.assertLess(metrics["triangulationAngleDegreesMedian"], 6)
        self.assertLess(metrics["referenceVisibleFraction"], 1)
        # The center point at [0,0,3] subtends atan(0.3/3).
        cross = np.cross([0, 0, 3], [-0.3, 0, 3])
        self.assertAlmostEqual(np.rad2deg(np.arctan2(np.linalg.norm(cross), 9)),
                               np.rad2deg(np.arctan(0.1)))

    def testOcclusionAndInvalidDepthAreExcluded(self):
        occluded = self.depth.copy()
        occluded[:, :80] = 1
        _, metrics = Geometry.measureReferenceVisibility(self.depth, occluded, self.intrinsics, np.eye(4), np.eye(4))
        self.assertEqual(metrics["referenceVisibleFraction"], 0.5)
        empty = np.zeros_like(self.depth)
        mask, metrics = Geometry.measureReferenceVisibility(empty, self.depth, self.intrinsics, np.eye(4), np.eye(4))
        self.assertIsNone(metrics["referenceVisibleFraction"])
        self.assertIsNone(metrics["triangulationAngleDegreesMedian"])
        self.assertFalse(mask.any())

    def testCvConversionAndDepthUnprojection(self):
        habitatPose = np.eye(4)
        habitatPose[:3, 3] = [2, 1.5, 4]
        points, valid = Geometry.unprojectDepth(self.depth, self.intrinsics,
                                               habitatPose @ Geometry.habitatFromCv)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(points[:, 2], 1)
        # Image row zero lies above the camera in the Y-up world.
        self.assertGreater(points[0, 1], 1.5)
        self.assertLess(points[-1, 1], 1.5)


if __name__ == "__main__":
    unittest.main()
