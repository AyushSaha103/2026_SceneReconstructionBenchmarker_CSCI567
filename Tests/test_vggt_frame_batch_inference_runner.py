"""Tests for VggtFrameBatchInferenceRunner using a fake VGGT model with a known answer."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from Helpers.replica_cad_parallax_set_reader import ReplicaCadParallaxSetReader
from Helpers.vggt_batch_scene_reconstructor import VggtBatchSceneReconstructor
from Helpers.vggt_frame_batch_inference_runner import VggtFrameBatchInferenceRunner
from Helpers.vggt_reconstruction_evaluator import VggtReconstructionEvaluator
from Tests.parallax_set_fixture import (
    FAKE_VGGT_FOCAL_LENGTH_PIXELS,
    VGGT_NATIVE_HEIGHT,
    VGGT_NATIVE_WIDTH,
    FakeVggtModel,
    writeSyntheticParallaxSet,
)

PREPROCESSED_HEIGHT, PREPROCESSED_WIDTH = 392, 518


class VggtFrameBatchInferenceRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporaryDirectory = tempfile.TemporaryDirectory()
        self.setDirectory = Path(self.temporaryDirectory.name) / "V99" / "baseline_0300mm"
        writeSyntheticParallaxSet(self.setDirectory, frameCount=4)
        self.fakeVggtModel = FakeVggtModel()

    def tearDown(self) -> None:
        self.temporaryDirectory.cleanup()

    def runFakeInference(self, frameIndexBatches: list[list[int]]) -> list[dict]:
        return VggtFrameBatchInferenceRunner.runVggtInferenceOnFrameBatches(frameIndexBatches, str(self.setDirectory), self.fakeVggtModel)

    def testOneBatchReturnsCamerasDepthAndBothWorldPoints(self) -> None:
        predictionBatches = self.runFakeInference([[0, 1, 2, 3]])
        self.assertEqual(len(predictionBatches), 1)
        predictionBatch = predictionBatches[0]
        self.assertEqual(predictionBatch["frameIndices"], [0, 1, 2, 3])
        self.assertEqual(predictionBatch["depthMaps"].shape, (4, PREPROCESSED_HEIGHT, PREPROCESSED_WIDTH))
        self.assertEqual(predictionBatch["depthConfidenceMaps"].shape, (4, PREPROCESSED_HEIGHT, PREPROCESSED_WIDTH))
        self.assertEqual(predictionBatch["depthUnprojectedWorldPoints"].shape, (4, PREPROCESSED_HEIGHT, PREPROCESSED_WIDTH, 3))
        self.assertEqual(predictionBatch["pointMapWorldPoints"].shape, (4, PREPROCESSED_HEIGHT, PREPROCESSED_WIDTH, 3))
        self.assertEqual(predictionBatch["pointMapConfidenceMaps"].shape, (4, PREPROCESSED_HEIGHT, PREPROCESSED_WIDTH))
        self.assertEqual(predictionBatch["cameraToWorldMatrices"].shape, (4, 4, 4))
        np.testing.assert_allclose(predictionBatch["cameraToWorldMatrices"][:, 0, 3], [0.0, 0.1, 0.2, 0.3], atol=1e-5)
        expectedFocalLength = (PREPROCESSED_WIDTH / 2) / np.tan(FakeVggtModel.HORIZONTAL_FIELD_OF_VIEW_RADIANS / 2)
        np.testing.assert_allclose(predictionBatch["cameraIntrinsicMatrices"][:, 0, 0], expectedFocalLength, rtol=1e-4)
        np.testing.assert_allclose(predictionBatch["depthUnprojectedWorldPoints"], predictionBatch["pointMapWorldPoints"], atol=1e-4)
        for timingKey in ("preprocessSeconds", "forwardSeconds", "postprocessSeconds"):
            self.assertGreaterEqual(predictionBatch[timingKey], 0.0)

    def testFramesReachTheModelInTheRequestedOrder(self) -> None:
        predictionBatch = self.runFakeInference([[3, 1]])[0]
        expectedTensor = VggtBatchSceneReconstructor.preprocessRgbFrameBatchForVggt(
            ReplicaCadParallaxSetReader.readRgbFrames(str(self.setDirectory), [3, 1])
        )
        np.testing.assert_allclose(predictionBatch["vggtOutputs"]["images"][0].numpy(), expectedTensor.numpy())

    def testEachBatchIsReturnedSeparately(self) -> None:
        predictionBatches = self.runFakeInference([[0, 1], [2, 3]])
        self.assertEqual([predictionBatch["frameIndices"] for predictionBatch in predictionBatches], [[0, 1], [2, 3]])
        self.assertEqual(predictionBatches[1]["depthMaps"].shape, (2, PREPROCESSED_HEIGHT, PREPROCESSED_WIDTH))

    def testBatchOverTenFramesIsRejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at most 10"):
            self.runFakeInference([list(range(11))])

    def testEmptyBatchesAreRejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one batch"):
            self.runFakeInference([])
        with self.assertRaisesRegex(ValueError, "no frame indices"):
            self.runFakeInference([[]])

    def testDuplicateFrameIndicesAreRejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "repeats a frame index"):
            self.runFakeInference([[0, 0, 1]])

    def testMissingFrameIsReported(self) -> None:
        with self.assertRaisesRegex(IndexError, "Frame 9"):
            self.runFakeInference([[0, 9]])

    def testWriteDepthUnprojectedPointCloudToPly(self) -> None:
        predictionBatch = self.runFakeInference([[0, 1]])[0]
        plyFilePath = Path(self.temporaryDirectory.name) / "Outputs" / "predicted.ply"
        keptPointCount = VggtFrameBatchInferenceRunner.writeDepthUnprojectedPointCloudToPly(predictionBatch, str(plyFilePath), 50.0)
        self.assertEqual(keptPointCount, 2 * PREPROCESSED_HEIGHT * PREPROCESSED_WIDTH)
        writtenPointCloud = o3d.io.read_point_cloud(str(plyFilePath))
        self.assertEqual(len(writtenPointCloud.points), keptPointCount)
        self.assertTrue(writtenPointCloud.has_colors())

    def testSavedPredictionsLoadBackIntoTheSameBatch(self) -> None:
        predictionBatch = self.runFakeInference([[0, 1, 2]])[0]
        npzFilePath = Path(self.temporaryDirectory.name) / "Outputs" / "V99" / "baseline_0300mm" / "vggt_predictions_batch_0.npz"
        VggtFrameBatchInferenceRunner.saveVggtPredictionBatch(predictionBatch, str(npzFilePath))
        loadedBatch = VggtFrameBatchInferenceRunner.loadVggtPredictionBatch(str(npzFilePath))
        self.assertEqual(loadedBatch["frameIndices"], [0, 1, 2])
        for timingKey in ("preprocessSeconds", "forwardSeconds", "postprocessSeconds"):
            self.assertAlmostEqual(loadedBatch[timingKey], predictionBatch[timingKey])
        for outputKey in VggtFrameBatchInferenceRunner.SAVED_FLOAT_OUTPUT_KEYS:
            np.testing.assert_array_equal(loadedBatch["vggtOutputs"][outputKey].numpy(), predictionBatch["vggtOutputs"][outputKey].numpy())
        np.testing.assert_allclose(
            loadedBatch["vggtOutputs"]["images"].numpy(), predictionBatch["vggtOutputs"]["images"].numpy(), atol=1.0 / 255.0
        )
        for geometryKey in ("cameraIntrinsicMatrices", "cameraToWorldMatrices", "depthMaps", "depthUnprojectedWorldPoints", "pointMapWorldPoints"):
            np.testing.assert_allclose(loadedBatch[geometryKey], predictionBatch[geometryKey], atol=1e-6)

    def testPredictionsFromAnotherSetAreRejected(self) -> None:
        predictionBatch = self.runFakeInference([[0, 1]])[0]
        npzFilePath = Path(self.temporaryDirectory.name) / "saved" / "vggt_predictions_batch_0.npz"
        VggtFrameBatchInferenceRunner.saveVggtPredictionBatch(predictionBatch, str(npzFilePath))
        loadedBatch = VggtFrameBatchInferenceRunner.loadVggtPredictionBatch(str(npzFilePath))
        VggtFrameBatchInferenceRunner.verifyPredictionBatchMatchesSetFrames(loadedBatch, str(self.setDirectory))
        otherSetDirectory = Path(self.temporaryDirectory.name) / "V99" / "baseline_0000mm"
        writeSyntheticParallaxSet(otherSetDirectory, frameCount=4, randomSeed=1)
        with self.assertRaisesRegex(ValueError, "were not made from"):
            VggtFrameBatchInferenceRunner.verifyPredictionBatchMatchesSetFrames(loadedBatch, str(otherSetDirectory))

    def testPredictionsAreAcceptedByTheVggtEvaluator(self) -> None:
        frameIndexBatches = [[0, 1, 2, 3]]
        nativeSetDirectory = Path(self.temporaryDirectory.name) / "V98" / "baseline_0300mm"
        writeSyntheticParallaxSet(
            nativeSetDirectory,
            frameCount=4,
            imageWidth=VGGT_NATIVE_WIDTH,
            imageHeight=VGGT_NATIVE_HEIGHT,
            focalLengthPixels=FAKE_VGGT_FOCAL_LENGTH_PIXELS,
        )
        predictionBatches = VggtFrameBatchInferenceRunner.runVggtInferenceOnFrameBatches(
            frameIndexBatches, str(nativeSetDirectory), self.fakeVggtModel
        )
        outputDirectory = Path(self.temporaryDirectory.name) / "Outputs" / "V98" / "baseline_0300mm"
        evaluationManifestPath = ReplicaCadParallaxSetReader.writeEvaluationManifest(
            str(nativeSetDirectory), str(outputDirectory), frameIndexBatches[0]
        )
        evaluationResult = VggtReconstructionEvaluator.evaluateVggtPredictionBatches(
            frameIndexBatches, evaluationManifestPath, predictionBatches, str(outputDirectory)
        )
        self.assertTrue((outputDirectory / "metrics.csv").is_file())
        metricRow = evaluationResult["metricRows"][0]
        self.assertEqual(metricRow["sceneId"], "V98_baseline_0300mm")
        self.assertIn("point cloud file", metricRow["referenceDescription"])
        self.assertTrue(np.isfinite(metricRow["filteredSymmetricChamferDistance"]))


if __name__ == "__main__":
    unittest.main()
