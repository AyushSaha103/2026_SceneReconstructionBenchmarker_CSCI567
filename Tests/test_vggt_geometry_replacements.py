"""Numerical regression checks for published geometry routines and their adapters."""

import unittest

import numpy as np
import torch
from vggt.utils.pose_enc import extri_intri_to_pose_encoding

from Helpers.point_cloud_alignment_and_chamfer_comparator import PointCloudAlignmentAndChamferComparator
from Helpers.vggt_batch_scene_reconstructor import VggtBatchSceneReconstructor
from Helpers.vggt_reconstruction_evaluator import VggtReconstructionEvaluator


class VggtGeometryReplacementsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sourcePoints = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.], [0., 0., 4.], [1., 2., 3.]])
        self.rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.translation = np.array([1.5, -2., 4.])

    def testSimilarityFitRecoversKnownTransformAndTupleInterface(self) -> None:
        referencePoints = 2.5 * self.sourcePoints @ self.rotation.T + self.translation
        transform = PointCloudAlignmentAndChamferComparator.estimateSimilarityTransformFromPairedPoints(self.sourcePoints, referencePoints)
        np.testing.assert_allclose(transform[:3, :3], 2.5 * self.rotation, atol=1e-12)
        np.testing.assert_allclose(transform[:3, 3], self.translation, atol=1e-12)
        scale, rotation, translation = PointCloudAlignmentAndChamferComparator.solveUmeyamaSimilarityTransformFromPairedPoints(
            self.sourcePoints, referencePoints
        )
        np.testing.assert_allclose(scale * self.sourcePoints @ rotation.T + translation, referencePoints, atol=1e-12)

    def testRigidFitKeepsUnitScale(self) -> None:
        centeredPoints = self.sourcePoints - self.sourcePoints.mean(axis=0)
        referencePoints = 2.5 * centeredPoints @ self.rotation.T + self.translation
        transform = PointCloudAlignmentAndChamferComparator.estimateSimilarityTransformFromPairedPoints(
            centeredPoints, referencePoints, withScaling=False
        )
        np.testing.assert_allclose(transform[:3, :3], self.rotation, atol=1e-12)
        np.testing.assert_allclose(transform[:3, 3], self.translation, atol=1e-12)

    def testSimilarityFitRejectsUndefinedScale(self) -> None:
        with self.assertRaisesRegex(ValueError, "no spread"):
            PointCloudAlignmentAndChamferComparator.estimateSimilarityTransformFromPairedPoints(np.ones((5, 3)), self.sourcePoints)

    def testNearestNeighborsAgreeWithDirectEuclideanDistances(self) -> None:
        # A large shared offset exposes cancellation in squared-norm distance formulas.
        referencePoints = self.sourcePoints + 1e8
        sourcePoints = referencePoints[[3, 0, 4]] + np.array([0.02, -0.01, 0.03])
        expectedDistances = np.linalg.norm(sourcePoints[:, None] - referencePoints[None], axis=-1)
        distances, indices = VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(sourcePoints, referencePoints)
        np.testing.assert_array_equal(indices, expectedDistances.argmin(axis=1))
        np.testing.assert_allclose(distances, expectedDistances.min(axis=1), atol=1e-12)

    def testNearestNeighborsHandleEmptyQueriesAndRejectEmptyReference(self) -> None:
        distances, indices = VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(np.empty((0, 3)), self.sourcePoints)
        self.assertEqual(distances.shape, (0,))
        self.assertEqual(indices.shape, (0,))
        with self.assertRaisesRegex(ValueError, "must contain points"):
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(self.sourcePoints, np.empty((0, 3)))

    def testPoseInversionAndDepthConsistencyWithRotatedTranslatedCameras(self) -> None:
        imageHeight, imageWidth = 4, 6
        cameraToWorld = np.stack([np.eye(4), np.eye(4)])
        cameraToWorld[1, :3, :3] = self.rotation
        cameraToWorld[1, :3, 3] = self.translation
        worldToCamera = np.linalg.inv(cameraToWorld)
        intrinsics = np.array([[3.5, 0., imageWidth / 2], [0., 3.5, imageHeight / 2], [0., 0., 1.]])
        poseEncoding = extri_intri_to_pose_encoding(
            torch.from_numpy(worldToCamera[None, :, :3, :]),
            torch.from_numpy(np.broadcast_to(intrinsics, (1, 2, 3, 3)).copy()),
            image_size_hw=(imageHeight, imageWidth),
        )
        depthMaps = np.linspace(1., 3., 2 * imageHeight * imageWidth).reshape(2, imageHeight, imageWidth)
        pixelRows, pixelColumns = np.indices((imageHeight, imageWidth))
        rays = np.stack([(pixelColumns - imageWidth / 2) / 3.5, (pixelRows - imageHeight / 2) / 3.5, np.ones_like(pixelRows)], axis=-1)
        cameraPoints = depthMaps[..., None] * rays
        worldPoints = np.stack([cameraPoints[frameIndex] @ cameraToWorld[frameIndex, :3, :3].T + cameraToWorld[frameIndex, :3, 3] for frameIndex in range(2)])
        outputs = {"pose_enc": poseEncoding, "world_points": worldPoints[None], "depth": depthMaps[None, ..., None]}
        for poseValues in (poseEncoding, poseEncoding.numpy()):
            decodedCameras = VggtBatchSceneReconstructor.extractCameraExtrinsicMatrices({**outputs, "pose_enc": poseValues})
            np.testing.assert_allclose(decodedCameras, cameraToWorld, atol=1e-6)
        parsedBatch = VggtReconstructionEvaluator._parseVggtPrediction(outputs, 0)
        consistency, strip = VggtReconstructionEvaluator._depthConsistencyFractionAndStrip(parsedBatch)
        self.assertLess(consistency, 1e-6)
        np.testing.assert_allclose(strip["errorMap"], 0., atol=1e-6)


if __name__ == "__main__":
    unittest.main()
