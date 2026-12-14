"""Analytic per-image geometry tests with occluded and unsupported surfaces."""

import unittest
import numpy as np

from Helpers.point_cloud_visibility import PointCloudVisibility


class PointCloudVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.visibility = PointCloudVisibility(absoluteToleranceMeters=.02, relativeTolerance=0.)
        self.frame = {"width": 5, "height": 5, "intrinsicsMatrix": [[1, 0, 2], [0, 1, 2], [0, 0, 1]],
                      "worldToCameraMatrix": np.eye(4).tolist()}
        self.depth = np.full((5, 5), 2., dtype=np.float32)
        self.depth[2, 3] = 0

    def testOcclusionDepthHolesOutsideAndInvalidPointsAreDistinct(self):
        points = np.array([[0, 0, 2], [0, 0, 4], [0, 0, 1], [8, 0, 2],
                           [0, 0, -2], [2, 0, 2], [np.nan, 0, 2]])
        result = self.visibility.determineViewablePoints(points, self.frame, self.depth)
        np.testing.assert_array_equal(result["classification"], [4, 2, 3, 0, 0, 1, 5])
        np.testing.assert_array_equal(np.flatnonzero(result["visibleMask"]), [0])
        self.assertEqual(int(sum(result["counts"])), len(points))

    def testWorldToCameraAndHalfOpenPixelBoundaries(self):
        points = np.array([[-5., 0, 2], [5., 0, 2], [-4.9, 0, 2]])
        result = self.visibility.determineViewablePoints(points, self.frame, self.depth)
        np.testing.assert_array_equal(result["classification"], [4, 0, 4])
        pose = np.eye(4)
        pose[0, 3] = -1
        self.frame["worldToCameraMatrix"] = pose.tolist()
        result = self.visibility.determineViewablePoints(np.array([[1, 0, 2]]), self.frame, self.depth)
        self.assertTrue(result["visibleMask"][0])

    def testFixedAbsoluteAndRelativeTolerances(self):
        points = np.array([[0, 0, 2.01], [0, 0, 2.03], [0, 0, 1.97]])
        result = self.visibility.determineViewablePoints(points, self.frame, self.depth)
        np.testing.assert_array_equal(result["classification"], [4, 2, 3])
        relative = PointCloudVisibility(absoluteToleranceMeters=0., relativeTolerance=.02)
        self.assertTrue(relative.determineViewablePoints(points, self.frame, self.depth)["visibleMask"].all())

    def testNonfiniteTargetDepthRemainsUnknown(self):
        self.depth[2, 2] = np.inf
        result = self.visibility.determineViewablePoints(np.array([[0, 0, 2]]), self.frame, self.depth)
        self.assertEqual(result["classification"][0], PointCloudVisibility.UNKNOWN_DEPTH)

    def testInvalidCalibrationAndParametersFail(self):
        with self.assertRaises(ValueError):
            PointCloudVisibility(relativeTolerance=float('nan'))
        self.frame["worldToCameraMatrix"] = np.zeros((4, 4)).tolist()
        with self.assertRaises(ValueError):
            self.visibility.determineViewablePoints(np.ones((1, 3)), self.frame, self.depth)


if __name__ == "__main__":
    unittest.main()
