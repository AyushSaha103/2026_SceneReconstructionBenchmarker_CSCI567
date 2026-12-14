"""Analytic camera/depth cases exercise the real vendored RoMa implementation."""

import unittest

import numpy as np
import torch

from Helpers.roma_depth_overlap_scorer import RomaDepthOverlapScorer


class RomaDepthOverlapScorerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.scorer = RomaDepthOverlapScorer(pixelSampleStride=1)
        self.depth = np.full((48, 64), 2., dtype=np.float32)
        self.intrinsics = np.array([[50., 0, 31.5], [0, 50., 23.5], [0, 0, 1.]])

    def prepareGeometry(self, depth=None, pose=None, intrinsics=None):
        return self.scorer.prepareFrameGeometry(self.depth if depth is None else depth,
                                                self.intrinsics if intrinsics is None else intrinsics,
                                                np.eye(4) if pose is None else pose)

    def testIdentityScoresOneWithoutCountingRomaBorderAsLostOverlap(self):
        geometry = self.prepareGeometry()
        result = self.scorer.scoreFramePair(geometry, geometry)
        self.assertEqual(result["overlap"], 1.)
        self.assertGreater(result["firstToSecond"]["unknownCount"], 0)
        self.assertEqual(result["firstToSecond"]["nonSharedCount"], 0)

    def testTranslatedPlaneHasExpectedAreaOverlap(self):
        # Translation .48m at z=2m and fx=50 moves the image by 12px.
        pose = np.eye(4)
        pose[0, 3] = .48
        result = self.scorer.scoreFramePair(self.prepareGeometry(), self.prepareGeometry(pose=pose))
        self.assertTrue(result["reliable"])
        self.assertAlmostEqual(result["overlap"], (64-12)/64, delta=.025)

    def testDepthDisagreementIsMeasuredNonShared(self):
        result = self.scorer.scoreFramePair(self.prepareGeometry(), self.prepareGeometry(depth=self.depth/2))
        self.assertEqual(result["overlap"], 0.)
        self.assertTrue(result["reliable"])

    def testMissingTargetDepthIsUnknownAndLowCoverageRejectsPair(self):
        depthWithHoles = self.depth.copy()
        depthWithHoles[:, :32] = 0
        result = self.scorer.scoreFramePair(self.prepareGeometry(), self.prepareGeometry(depth=depthWithHoles))
        self.assertIsNone(result["overlap"])
        self.assertGreater(result["firstToSecond"]["unknownCount"], 1000)
        self.assertIn("insufficient_assessable_source_depth", result["firstToSecond"]["rejectionReasons"])
        permissiveScorer = RomaDepthOverlapScorer(pixelSampleStride=1, minAssessableFraction=0.)
        first = permissiveScorer.prepareFrameGeometry(self.depth, self.intrinsics, np.eye(4))
        second = permissiveScorer.prepareFrameGeometry(depthWithHoles, self.intrinsics, np.eye(4))
        self.assertEqual(permissiveScorer.scoreFramePair(first, second)["overlap"], 1.)

    def testNoDepthAndNonfiniteDepthDoNotProduceFalseOverlap(self):
        invalidDepth = np.full_like(self.depth, np.nan)
        invalidDepth[0, 0], invalidDepth[0, 1] = np.inf, -1
        result = self.scorer.scoreFramePair(self.prepareGeometry(depth=invalidDepth), self.prepareGeometry())
        self.assertIsNone(result["overlap"])
        self.assertEqual(result["firstToSecond"]["validSourceCount"], 0)

    def testDisjointAndBehindCamerasScoreZero(self):
        for axis, distance in ((0, 20.), (2, 5.)):
            pose = np.eye(4)
            pose[axis, 3] = distance
            result = self.scorer.scoreFramePair(self.prepareGeometry(), self.prepareGeometry(pose=pose))
            self.assertEqual(result["overlap"], 0.)

    def testDifferentIntrinsicsProduceDirectionalAsymmetryAndMinimum(self):
        zoomIntrinsics = self.intrinsics.copy()
        zoomIntrinsics[:2, :2] *= 2
        result = self.scorer.scoreFramePair(self.prepareGeometry(), self.prepareGeometry(intrinsics=zoomIntrinsics))
        self.assertLess(result["firstToSecond"]["overlap"], .3)
        self.assertEqual(result["secondToFirst"]["overlap"], 1.)
        self.assertEqual(result["overlap"], result["firstToSecond"]["overlap"])

    def testStridePreservesCalibratedGeometry(self):
        scorer = RomaDepthOverlapScorer(pixelSampleStride=4)
        geometry = scorer.prepareFrameGeometry(self.depth, self.intrinsics, np.eye(4))
        self.assertEqual(geometry["romaIntrinsics"][0, 0, 2], self.intrinsics[0, 2]/4 + .5)
        self.assertEqual(scorer.scoreFramePair(geometry, geometry)["overlap"], 1.)

    def testSingularPoseOrIntrinsicsFailsClearly(self):
        with self.assertRaises(ValueError):
            self.prepareGeometry(pose=np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            self.prepareGeometry(intrinsics=np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
