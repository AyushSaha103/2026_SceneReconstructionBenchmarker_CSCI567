"""Tests for VggtReconstructionEvaluator's pixel-matched ground-truth scoring and sweep figures."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Helpers.replica_cad_parallax_set_reader import ReplicaCadParallaxSetReader
from Helpers.vggt_frame_batch_inference_runner import VggtFrameBatchInferenceRunner
from Helpers.vggt_reconstruction_evaluator import VggtReconstructionEvaluator
from Tests.parallax_set_fixture import (
    FAKE_VGGT_FOCAL_LENGTH_PIXELS,
    VGGT_NATIVE_HEIGHT,
    VGGT_NATIVE_WIDTH,
    FakeVggtModel,
    writeSyntheticParallaxSet,
)

FRAME_INDICES = [0, 1, 2, 3]


class VggtReconstructionEvaluatorGroundTruthTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporaryDirectory = tempfile.TemporaryDirectory()
        self.temporaryPath = Path(self.temporaryDirectory.name)

    def tearDown(self) -> None:
        self.temporaryDirectory.cleanup()

    def writeNativeSet(self, setName: str, cameraStepMeters: float = 0.1) -> Path:
        setDirectory = self.temporaryPath / "Examples" / setName
        writeSyntheticParallaxSet(
            setDirectory,
            frameCount=len(FRAME_INDICES),
            imageWidth=VGGT_NATIVE_WIDTH,
            imageHeight=VGGT_NATIVE_HEIGHT,
            cameraStepMeters=cameraStepMeters,
            focalLengthPixels=FAKE_VGGT_FOCAL_LENGTH_PIXELS,
        )
        return setDirectory

    def evaluateSet(
        self,
        setDirectory: Path,
        fakeVggtModel: FakeVggtModel,
        frameIndexBatches: list[list[int]] | None = None,
        manifestFrameIndices: list[int] | None = None,
        removeGroundTruthFrames: bool = False,
    ) -> tuple[dict, Path]:
        frameIndexBatches = frameIndexBatches or [FRAME_INDICES]
        predictionBatches = VggtFrameBatchInferenceRunner.runVggtInferenceOnFrameBatches(frameIndexBatches, str(setDirectory), fakeVggtModel)
        outputDirectory = self.temporaryPath / "Outputs" / setDirectory.parent.name / setDirectory.name
        manifestPath = Path(ReplicaCadParallaxSetReader.writeEvaluationManifest(
            str(setDirectory), str(outputDirectory), manifestFrameIndices or frameIndexBatches[0]
        ))
        if removeGroundTruthFrames:
            evaluationManifest = json.loads(manifestPath.read_text(encoding="utf-8"))
            del evaluationManifest["groundTruthFramesFilePath"]
            manifestPath.write_text(json.dumps(evaluationManifest), encoding="utf-8")
        evaluationResult = VggtReconstructionEvaluator.evaluateVggtPredictionBatches(
            frameIndexBatches, str(manifestPath), predictionBatches, str(outputDirectory)
        )
        return evaluationResult["metricRows"][0], outputDirectory

    def testExactPredictionInOtherUnitsScoresNearZero(self) -> None:
        metricRow, _ = self.evaluateSet(self.writeNativeSet("V99/baseline_0300mm"), FakeVggtModel(sceneScale=0.5))
        self.assertAlmostEqual(metricRow["alignmentScale"], 2.0, places=3)
        self.assertLess(metricRow["depthAbsoluteRelativeError"], 1e-4)
        self.assertLess(metricRow["depthMedianScaledAbsoluteRelativeError"], 1e-4)
        self.assertGreater(metricRow["depthDeltaBelow125"], 0.9999)
        self.assertLess(metricRow["depthCameraMedianPointErrorMeters"], 1e-4)
        self.assertLess(metricRow["pointMapMedianPointErrorMeters"], 1e-4)
        # The fixture's K uses cx = (W - 1) / 2 and VGGT uses W / 2, a constant 3.7 mm shift at 2 m.
        self.assertLess(metricRow["cameraCenterMeanErrorMeters"], 5e-3)
        self.assertLess(metricRow["cameraRotationMeanErrorDegrees"], 0.05)
        self.assertLess(metricRow["sharedRegionDepthAbsoluteRelativeError"], 1e-4)
        self.assertLess(metricRow["sharedRegionMedianPointErrorMeters"], 1e-4)
        self.assertEqual(metricRow["seriesId"], "V99")
        self.assertAlmostEqual(metricRow["baselineMeters"], 0.3)
        self.assertLess(metricRow["filteredMedianAccuracyDistance"], 0.05)

    def testBadlyPredictedPixelsDoNotPullTheAlignment(self) -> None:
        # 15% of pixels three times too far away, like a window or a far wall VGGT gets wrong.
        metricRow, _ = self.evaluateSet(self.writeNativeSet("V99/baseline_0300mm"), FakeVggtModel(sceneScale=0.5, outlierFraction=0.15))
        self.assertAlmostEqual(metricRow["alignmentScale"], 2.0, places=3)
        self.assertLess(metricRow["depthCameraMedianPointErrorMeters"], 1e-4)
        self.assertLess(metricRow["pointMapMedianPointErrorMeters"], 1e-4)
        self.assertLess(metricRow["cameraCenterMeanErrorMeters"], 5e-3)
        # The wrong pixels still count against VGGT: AbsRel is about 0.15 * (3 - 1).
        self.assertAlmostEqual(metricRow["depthAbsoluteRelativeError"], 0.3, delta=0.01)
        # The alignment-free cross-check agrees: median scaling recovers the same 2x scale.
        self.assertAlmostEqual(metricRow["depthMedianScaledAbsoluteRelativeError"], 0.3, delta=0.01)

    def testGroundTruthFramesMustMatchTheBatchFrames(self) -> None:
        setDirectory = self.writeNativeSet("V99/baseline_0300mm")
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.evaluateSet(setDirectory, FakeVggtModel(), frameIndexBatches=[[0, 1]], manifestFrameIndices=FRAME_INDICES)

    def testGroundTruthGridMustMatchThePredictionGrid(self) -> None:
        setDirectory = self.temporaryPath / "Examples" / "V99" / "baseline_0300mm"
        # 56 x 42 frames are resized to 518 x 392 before VGGT, so pixels no longer pair up.
        writeSyntheticParallaxSet(setDirectory, frameCount=len(FRAME_INDICES))
        with self.assertRaisesRegex(ValueError, "pixel grid"):
            self.evaluateSet(setDirectory, FakeVggtModel())

    def testWithoutGroundTruthFramesTheIcpPathStillScores(self) -> None:
        metricRow, _ = self.evaluateSet(self.writeNativeSet("V99/baseline_0300mm"), FakeVggtModel(), removeGroundTruthFrames=True)
        for fieldName in VggtReconstructionEvaluator.GROUND_TRUTH_METRIC_FIELD_NAMES:
            self.assertIsNone(metricRow[fieldName])
        self.assertTrue(np.isfinite(metricRow["filteredSymmetricChamferDistance"]))

    def testSweepMergesSetsAndPlotsAgainstCameraBaseline(self) -> None:
        metricsJsonFilePaths = []
        for setName, cameraStepMeters in (("V99/baseline_0000mm", 0.0), ("V99/baseline_0300mm", 0.1)):
            _, outputDirectory = self.evaluateSet(self.writeNativeSet(setName, cameraStepMeters), FakeVggtModel())
            metricsJsonFilePaths.append(str(outputDirectory / "metrics.json"))
        sweepDirectory = self.temporaryPath / "Outputs" / "sweep"
        sweepResult = VggtReconstructionEvaluator.writeMetricSweep(metricsJsonFilePaths, str(sweepDirectory))
        np.testing.assert_allclose(sorted(metricRow["baselineMeters"] for metricRow in sweepResult["metricRows"]), [0.0, 0.3])
        self.assertIn("Camera baseline (m)", sweepResult["summaryText"])
        self.assertTrue((sweepDirectory / "metrics.csv").is_file())
        self.assertTrue((sweepDirectory / "sweep_summary.txt").is_file())
        for figureName in (
            "metric_curves.png",
            "interactive_metric_curves.html",
            "ground_truth_metric_curves.png",
            "interactive_ground_truth_metric_curves.html",
        ):
            self.assertTrue((sweepDirectory / "figures" / figureName).is_file(), figureName)

    def testSweepStillPlotsRowsWrittenBeforeSeriesAndBaselineExisted(self) -> None:
        _, outputDirectory = self.evaluateSet(self.writeNativeSet("V99/baseline_0300mm"), FakeVggtModel())
        metricRows = json.loads((outputDirectory / "metrics.json").read_text(encoding="utf-8"))
        for metricRow in metricRows:
            for fieldName in ("seriesId", "baselineMeters", *VggtReconstructionEvaluator.GROUND_TRUTH_METRIC_FIELD_NAMES):
                metricRow.pop(fieldName)
        oldMetricsJsonPath = self.temporaryPath / "old_metrics.json"
        oldMetricsJsonPath.write_text(json.dumps(metricRows), encoding="utf-8")
        sweepResult = VggtReconstructionEvaluator.writeMetricSweep([str(oldMetricsJsonPath)], str(self.temporaryPath / "Outputs" / "old_sweep"))
        self.assertIn("Mean sampled frame index", sweepResult["summaryText"])
        self.assertFalse((self.temporaryPath / "Outputs" / "old_sweep" / "figures" / "ground_truth_metric_curves.png").exists())


if __name__ == "__main__":
    unittest.main()
