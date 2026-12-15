"""Tests for ReplicaCadParallaxSetReader on a synthetic parallax set."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

from Helpers.replica_cad_parallax_set_reader import ReplicaCadParallaxSetReader
from Tests.parallax_set_fixture import writeSyntheticParallaxSet


class ReplicaCadParallaxSetReaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporaryDirectory = tempfile.TemporaryDirectory()
        self.setDirectory = Path(self.temporaryDirectory.name) / "V99" / "baseline_0300mm"
        writeSyntheticParallaxSet(self.setDirectory, frameCount=4)

    def tearDown(self) -> None:
        self.temporaryDirectory.cleanup()

    def testReadRgbFramesReturnsRequestedFramesInOrder(self) -> None:
        rgbFrames = ReplicaCadParallaxSetReader.readRgbFrames(str(self.setDirectory), [2, 0])
        self.assertEqual(len(rgbFrames), 2)
        self.assertEqual(rgbFrames[0].shape, (42, 56, 3))
        self.assertEqual(rgbFrames[0].dtype, np.uint8)
        np.testing.assert_array_equal(rgbFrames[0], np.asarray(Image.open(self.setDirectory / "rgb" / "02.png")))
        np.testing.assert_array_equal(rgbFrames[1], np.asarray(Image.open(self.setDirectory / "rgb" / "00.png")))

    def testReadRgbFramesRejectsMissingFrameIndex(self) -> None:
        with self.assertRaisesRegex(IndexError, "Frame 7"):
            ReplicaCadParallaxSetReader.readRgbFrames(str(self.setDirectory), [0, 7])

    def testReadingAFolderWithoutManifestFails(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "manifest.json"):
            ReplicaCadParallaxSetReader.readRgbFrames(str(self.setDirectory.parent), [0])

    def testReadGroundTruthCamerasAndDepthForSelectedFrames(self) -> None:
        groundTruthCameras = ReplicaCadParallaxSetReader.readGroundTruthCameras(str(self.setDirectory), [1, 3])
        self.assertEqual(groundTruthCameras["cameraToWorldMatrices"].shape, (2, 4, 4))
        np.testing.assert_allclose(groundTruthCameras["cameraToWorldMatrices"][:, 0, 3], [0.1, 0.3])
        self.assertAlmostEqual(groundTruthCameras["intrinsicMatrix"][0, 0], 40.0)
        depthMaps = ReplicaCadParallaxSetReader.readGroundTruthDepthMaps(str(self.setDirectory), [1, 3])
        self.assertEqual(depthMaps.shape, (2, 42, 56))
        np.testing.assert_allclose(depthMaps, 2.0)

    def testBuildSceneIdJoinsViewAndBaselineFolders(self) -> None:
        self.assertEqual(ReplicaCadParallaxSetReader.buildSceneId(str(self.setDirectory)), "V99_baseline_0300mm")

    def testWriteEvaluationManifestWritesOnlyIntoOutputFolder(self) -> None:
        filesBefore = sorted(str(path) for path in self.setDirectory.rglob("*"))
        outputDirectory = Path(self.temporaryDirectory.name) / "Outputs" / "V99" / "baseline_0300mm"
        manifestPath = Path(ReplicaCadParallaxSetReader.writeEvaluationManifest(str(self.setDirectory), str(outputDirectory), [0, 1, 2, 3]))
        self.assertEqual(sorted(str(path) for path in self.setDirectory.rglob("*")), filesBefore)
        self.assertEqual(manifestPath, outputDirectory / "evaluation_manifest.json")
        evaluationManifest = json.loads(manifestPath.read_text(encoding="utf-8"))
        self.assertEqual(evaluationManifest["sceneId"], "V99_baseline_0300mm")
        self.assertEqual(Path(evaluationManifest["referencePointCloudFilePath"]).parent, outputDirectory.resolve())
        self.assertTrue(Path(evaluationManifest["referencePointCloudFilePath"]).is_file())
        self.assertAlmostEqual(evaluationManifest["baselineMeters"], 0.3)
        cameraIntrinsics = json.loads((outputDirectory / evaluationManifest["cameraIntrinsicsFilePath"]).read_text(encoding="utf-8"))
        self.assertEqual(cameraIntrinsics["full_resolution"]["width"], 56)
        self.assertEqual(cameraIntrinsics["full_resolution"]["height"], 42)
        self.assertAlmostEqual(cameraIntrinsics["full_resolution"]["fx"], 40.0)

    def testWriteEvaluationManifestRefusesOutputInsideTheSetFolder(self) -> None:
        filesBefore = sorted(str(path) for path in self.setDirectory.rglob("*"))
        for outputDirectory in (self.setDirectory, self.setDirectory / "evaluation"):
            with self.assertRaisesRegex(ValueError, "inside the parallax set folder"):
                ReplicaCadParallaxSetReader.writeEvaluationManifest(str(self.setDirectory), str(outputDirectory), [0])
        self.assertEqual(sorted(str(path) for path in self.setDirectory.rglob("*")), filesBefore)

    def testVerifyParallaxSetFolderNamesWhatIsMissing(self) -> None:
        ReplicaCadParallaxSetReader.verifyParallaxSetFolder(str(self.setDirectory))
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            ReplicaCadParallaxSetReader.verifyParallaxSetFolder(str(self.setDirectory.parent / "baseline_9999mm"))
        (self.setDirectory / "ground_truth_merged.ply").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "ground_truth_merged.ply"):
            ReplicaCadParallaxSetReader.verifyParallaxSetFolder(str(self.setDirectory))

    def testReferenceCloudIsMovedIntoTheFirstCameraFrame(self) -> None:
        outputDirectory = Path(self.temporaryDirectory.name) / "Outputs"
        manifestPath = ReplicaCadParallaxSetReader.writeEvaluationManifest(str(self.setDirectory), str(outputDirectory), [1, 2])
        evaluationManifest = json.loads(Path(manifestPath).read_text(encoding="utf-8"))
        self.assertEqual(evaluationManifest["referenceFrameIndex"], 1)
        referencePoints = np.asarray(o3d.io.read_point_cloud(evaluationManifest["referencePointCloudFilePath"]).points)
        groundTruthPoints = np.asarray(o3d.io.read_point_cloud(str(self.setDirectory / "ground_truth_merged.ply")).points)
        # Camera 1 sits at x = 0.1 in the ground-truth world, so its frame shifts every point by -0.1 in x.
        np.testing.assert_allclose(referencePoints, groundTruthPoints - np.array([0.1, 0.0, 0.0]), atol=1e-9)

    def testGroundTruthFramesAreWrittenInTheFirstCameraFrame(self) -> None:
        outputDirectory = Path(self.temporaryDirectory.name) / "Outputs"
        manifestPath = Path(ReplicaCadParallaxSetReader.writeEvaluationManifest(str(self.setDirectory), str(outputDirectory), [1, 3]))
        evaluationManifest = json.loads(manifestPath.read_text(encoding="utf-8"))
        self.assertEqual(evaluationManifest["seriesId"], "V99")
        self.assertEqual(evaluationManifest["referenceFrameIndex"], 1)
        groundTruthFrames = np.load(outputDirectory / evaluationManifest["groundTruthFramesFilePath"])
        self.assertEqual(groundTruthFrames["frameIndices"].tolist(), [1, 3])
        self.assertEqual(groundTruthFrames["depthMaps"].shape, (2, 42, 56))
        np.testing.assert_allclose(groundTruthFrames["cameraToWorldMatrices"][:, 0, 3], [0.0, 0.2], atol=1e-12)
        self.assertAlmostEqual(float(groundTruthFrames["intrinsicMatrix"][0, 0]), 40.0)
        self.assertFalse(groundTruthFrames["sharedRegionPixelMask"].any())

    def testSharedRegionMaskMarksStartingViewPixels(self) -> None:
        sharedGrid = np.load(self.setDirectory.parent / "shared_reference_mask.npz")["mask"]
        pixelMask = ReplicaCadParallaxSetReader.readSharedRegionPixelMask(str(self.setDirectory), [0, 2])
        self.assertEqual(pixelMask.shape, (2, 42, 56))
        np.testing.assert_array_equal(pixelMask[0, ::4, ::4], sharedGrid)
        self.assertFalse(pixelMask[0, 1, 1])
        self.assertFalse(pixelMask[1].any())
        self.assertEqual(int(pixelMask.sum()), int(sharedGrid.sum()))


if __name__ == "__main__":
    unittest.main()
