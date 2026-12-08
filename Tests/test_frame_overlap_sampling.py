"""Geometry, tracking, selection, encoding, and failure-path regression checks."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from Helpers.frame_area_overlap_estimator import FrameAreaOverlapEstimator
from Helpers.frame_overlap_video_sampler import FrameOverlapVideoSampler
from Helpers.synthetic_overlap_video_generator import SyntheticOverlapVideoGenerator


class FrameOverlapSamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporaryDirectory = tempfile.TemporaryDirectory()
        self.directoryPath = Path(self.temporaryDirectory.name)
        cv2.setRNGSeed(567)

    def tearDown(self) -> None:
        self.temporaryDirectory.cleanup()

    def testIdentityTranslationAndDirectionalScale(self) -> None:
        estimator = FrameAreaOverlapEstimator()
        self.assertEqual(estimator.estimateFrameOverlapFromHomography(np.eye(3), 480, 360), 1.0)
        self.assertEqual(estimator.estimateFrameOverlapFromHomography(np.eye(3) * 1e-20, 480, 360), 1.0)
        self.assertEqual(estimator.estimateFrameOverlapFromHomography(-np.eye(3), 480, 360), 1.0)
        for translationPixels in (-96, 96):
            homography = np.array([[1, 0, translationPixels], [0, 1, 0], [0, 0, 1]], dtype=float)
            self.assertAlmostEqual(estimator.estimateFrameOverlapFromHomography(homography, 480, 360), 0.8)
        self.assertEqual(estimator.estimateFrameOverlapFromHomography(np.diag([2.0, 2.0, 1.0]), 480, 360), 0.25)
        self.assertEqual(estimator.estimateFrameOverlapFromHomography(np.diag([0.5, 0.5, 1.0]), 480, 360), 1.0)

    def testUnevenGridUsesEqualAreaCells(self) -> None:
        homography = np.array([[1, 0, -33], [0, 1, 0], [0, 0, 1]], dtype=float)
        estimatedOverlap = FrameAreaOverlapEstimator.estimateFrameOverlapFromHomography(homography, 101, 73, 8)
        self.assertAlmostEqual(estimatedOverlap, 1 - 33 / 101, delta=1 / 13)

    def testInvalidMappingsAreRejected(self) -> None:
        for homography in (
            np.zeros((3, 3)), np.full((3, 3), np.nan),
            np.array([[1, 0, 0], [0, 1, 0], [-1 / 240, 0, 1]]),
            np.array([[-1, 0, 480], [0, 1, 0], [0, 0, 1]]),
        ):
            with self.subTest(homography=homography), self.assertRaises(ValueError):
                FrameAreaOverlapEstimator.estimateFrameOverlapFromHomography(homography, 480, 360)

    def testFeatureDropoutDoesNotDirectlyLowerOverlap(self) -> None:
        randomGenerator = np.random.default_rng(567)
        keyframePoints = randomGenerator.uniform([120, 20], [460, 340], (100, 2)).astype(np.float32)
        candidatePoints = keyframePoints - np.array([96, 0], dtype=np.float32)
        estimator = FrameAreaOverlapEstimator()
        fullEstimate = estimator.estimateOverlapFromCorrespondences(keyframePoints, candidatePoints, 480, 360)
        sparseEstimate = estimator.estimateOverlapFromCorrespondences(keyframePoints[:20], candidatePoints[:20], 480, 360)
        self.assertEqual(fullEstimate["status"], "reliable")
        self.assertEqual(sparseEstimate["status"], "reliable")
        self.assertAlmostEqual(fullEstimate["overlapFraction"], 0.8)
        self.assertAlmostEqual(sparseEstimate["overlapFraction"], 0.8)

    def testRansacRejectsOutliers(self) -> None:
        randomGenerator = np.random.default_rng(568)
        keyframePoints = randomGenerator.uniform([120, 20], [460, 340], (120, 2)).astype(np.float32)
        candidatePoints = keyframePoints - np.array([96, 0], dtype=np.float32)
        candidatePoints[80:] = randomGenerator.uniform([0, 0], [480, 360], (40, 2))
        overlapEstimate = FrameAreaOverlapEstimator().estimateOverlapFromCorrespondences(keyframePoints, candidatePoints, 480, 360)
        self.assertEqual(overlapEstimate["status"], "reliable")
        self.assertAlmostEqual(overlapEstimate["overlapFraction"], 0.8, delta=0.01)
        self.assertLess(overlapEstimate["inlierCount"], overlapEstimate["matchCount"])

    def testWeakSpatialSupportAndMissingMatchesAreUnknown(self) -> None:
        estimator = FrameAreaOverlapEstimator()
        clusterPoints = np.random.default_rng(5).uniform([200, 100], [215, 115], (30, 2)).astype(np.float32)
        clusterEstimate = estimator.estimateOverlapFromCorrespondences(clusterPoints, clusterPoints, 480, 360)
        self.assertEqual(clusterEstimate["status"], "insufficientSpatialSupport")
        self.assertIsNone(clusterEstimate["overlapFraction"])
        emptyEstimate = estimator.estimateOverlapFromCorrespondences(np.empty((0, 2)), np.empty((0, 2)), 480, 360)
        self.assertIsNone(emptyEstimate["overlapFraction"])
        self.assertEqual(emptyEstimate["status"], "insufficientMatches")

    def testPyrLkTracksFromOriginalKeyframeCoordinates(self) -> None:
        randomGenerator = np.random.default_rng(3)
        textureImage = randomGenerator.integers(0, 256, (120, 200, 3), dtype=np.uint8)
        textureImage = cv2.GaussianBlur(textureImage, (3, 3), 0)
        estimator = FrameAreaOverlapEstimator(gridSampleStride=2)
        estimator.resetKeyframe(textureImage[:, :160])
        for sourceFrameIndex in range(1, 9):
            overlapEstimate = estimator.estimateCandidateOverlap(textureImage[:, 2 * sourceFrameIndex:160 + 2 * sourceFrameIndex])
        self.assertEqual(overlapEstimate["status"], "reliable")
        self.assertAlmostEqual(overlapEstimate["overlapFraction"], 0.9, delta=0.015)

    def testTexturelessTrackingIsUnknown(self) -> None:
        emptyFrame = np.zeros((120, 160, 3), dtype=np.uint8)
        estimator = FrameAreaOverlapEstimator()
        estimator.resetKeyframe(emptyFrame)
        self.assertIsNone(estimator.estimateCandidateOverlap(emptyFrame)["overlapFraction"])

    def testXFeatAdapterUsesDirectRgbMatches(self) -> None:
        # An adapter check, not a claim to have run the optional pretrained model.
        keyframePoints = np.random.default_rng(7).uniform([30, 10], [150, 110], (40, 2)).astype(np.float32)
        featureMatcher = Mock()
        featureMatcher.match_xfeat.return_value = (keyframePoints, keyframePoints - [16, 0])
        estimator = FrameAreaOverlapEstimator(flowMethod="xfeat", xFeatureMatcher=featureMatcher)
        keyframeBgrFrame = np.full((120, 160, 3), [10, 20, 30], dtype=np.uint8)
        estimator.resetKeyframe(keyframeBgrFrame)
        overlapEstimate = estimator.estimateCandidateOverlap(keyframeBgrFrame)
        self.assertAlmostEqual(overlapEstimate["overlapFraction"], 0.9)
        np.testing.assert_array_equal(featureMatcher.match_xfeat.call_args.args[0][0, 0], [30, 20, 10])

    def testClosestBracketReprocessesLookaheadWithoutLosingFrames(self) -> None:
        frameCapture = Mock()
        frameCapture.read.side_effect = [(True, np.full((8, 8, 3), value, np.uint8)) for value in range(4)] + [(False, None)]
        frameCapture.get.return_value = 0.0
        estimator = Mock()
        estimator.estimateCandidateOverlap.side_effect = [{"overlapFraction": value} for value in (0.9, 0.5, 0.8, 0.7)]
        selectionSummary = {"sourceFrameCount": 0}
        selectedFrames = list(FrameOverlapVideoSampler.selectVideoFramesAtTargetOverlap(frameCapture, estimator, 0.8, 0.0, 30.0, selectionSummary))
        self.assertEqual([record["sourceFrameIndex"] for _, record in selectedFrames], [0, 1, 2, 3])
        self.assertEqual([record["referenceSourceFrameIndex"] for _, record in selectedFrames], [None, 0, 1, 2])
        self.assertEqual(selectionSummary["sourceFrameCount"], 4)
        self.assertEqual([int(call.args[0][0, 0, 0]) for call in estimator.estimateCandidateOverlap.call_args_list], [1, 2, 2, 3])

    def testKeepAllPreservesFramesAndDoesNotClaimPerfectOverlap(self) -> None:
        sourcePath = self.directoryPath / "source.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 8, 4)
        samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
            str(sourcePath), str(self.directoryPath / "all.mp4"), FrameAreaOverlapEstimator(),
            targetOverlap=1.0, outputWidth=160, outputHeight=120, videoCodec="mp4v",
        )
        metadata = json.loads(Path(samplingResult["metadataFilePath"]).read_text())
        self.assertEqual(samplingResult["selectedFrameCount"], 8)
        self.assertEqual([record["sourceFrameIndex"] for record in metadata["selectedFrames"]], list(range(8)))
        self.assertTrue(all(record["overlapEstimate"] is None for record in metadata["selectedFrames"]))
        self.assertEqual(metadata["verification"]["decodedFrameCount"], 8)

    def testStaticVideoDoesNotForceLastFrame(self) -> None:
        sourcePath = self.directoryPath / "static.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 12, 0)
        samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
            str(sourcePath), str(self.directoryPath / "static_sampled.mp4"), FrameAreaOverlapEstimator(),
            targetOverlap=0.5, outputWidth=160, outputHeight=120, videoCodec="mp4v",
        )
        metadata = json.loads(Path(samplingResult["metadataFilePath"]).read_text())
        self.assertEqual(samplingResult["selectedFrameCount"], 1)
        self.assertEqual(metadata["selectionSummary"]["unselectedTailFrameCount"], 11)

    def testTranslatingVideoMatchesAnalyticOverlapAndRescalesIntrinsics(self) -> None:
        sourcePath = self.directoryPath / "pan.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 41, 2)
        samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
            str(sourcePath), str(self.directoryPath / "sampled.mp4"), FrameAreaOverlapEstimator(gridSampleStride=2),
            targetOverlap=0.8, overlapTolerance=0.015, outputWidth=80, outputHeight=60, videoCodec="mp4v",
            cameraIntrinsics={"width": 160, "height": 120, "fx": 160, "fy": 180, "cx": 80, "cy": 60},
        )
        metadata = json.loads(Path(samplingResult["metadataFilePath"]).read_text())
        self.assertGreater(samplingResult["selectedFrameCount"], 2)
        self.assertEqual(metadata["selectionSummary"]["resetFrameCount"], 0)
        for selectionRecord in metadata["selectedFrames"][1:]:
            indexGap = selectionRecord["sourceFrameIndex"] - selectionRecord["referenceSourceFrameIndex"]
            analyticOverlap = 1 - indexGap * 2 / 160
            self.assertAlmostEqual(selectionRecord["overlapEstimate"]["overlapFraction"], analyticOverlap, delta=0.015)
            self.assertTrue(selectionRecord["withinTargetTolerance"])
        calibration = json.loads(Path(samplingResult["cameraIntrinsicsFilePath"]).read_text())["full_resolution"]
        self.assertEqual([calibration[fieldName] for fieldName in ("width", "height", "fx", "fy", "cx", "cy")], [80, 60, 80, 90, 40, 30])

    def testSceneCutPreservedAsUnknownReset(self) -> None:
        sourcePath = self.directoryPath / "cut.mp4"
        videoWriter = cv2.VideoWriter(str(sourcePath), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
        randomGenerator = np.random.default_rng(12)
        firstFrame = randomGenerator.integers(0, 256, (120, 160, 3), dtype=np.uint8)
        secondFrame = np.zeros_like(firstFrame)
        for sourceFrame in (firstFrame, firstFrame, secondFrame):
            videoWriter.write(sourceFrame)
        videoWriter.release()
        samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
            str(sourcePath), str(self.directoryPath / "cut_sampled.mp4"), FrameAreaOverlapEstimator(),
            outputWidth=160, outputHeight=120, videoCodec="mp4v",
        )
        metadata = json.loads(Path(samplingResult["metadataFilePath"]).read_text())
        cutRecord = metadata["selectedFrames"][-1]
        self.assertEqual(cutRecord["sourceFrameIndex"], 2)
        self.assertEqual(cutRecord["selectionReason"], "unreliableReset")
        self.assertEqual(cutRecord["segmentIndex"], 1)
        self.assertIsNone(cutRecord["overlapEstimate"]["overlapFraction"])

    def testInvalidParametersAndExistingOutputsAreRejected(self) -> None:
        sourcePath = self.directoryPath / "source.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 2, 0)
        for invalidParameters in ({"targetOverlap": -0.1}, {"targetOverlap": float("nan")}, {"targetFps": 0}, {"outputWidth": 81}):
            with self.subTest(parameters=invalidParameters), self.assertRaises(ValueError):
                FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(str(sourcePath), str(self.directoryPath / "bad.mp4"), FrameAreaOverlapEstimator(), **invalidParameters)
        with self.assertRaises(ValueError):
            FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(str(sourcePath), str(sourcePath), FrameAreaOverlapEstimator())
        existingOutputPath = self.directoryPath / "existing.mp4"
        existingOutputPath.write_bytes(b"preserve this existing output")
        with self.assertRaises(FileExistsError):
            FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(str(sourcePath), str(existingOutputPath), FrameAreaOverlapEstimator())
        self.assertEqual(existingOutputPath.read_bytes(), b"preserve this existing output")

    def testEncodingFailureDoesNotPublishPartialVideo(self) -> None:
        sourcePath = self.directoryPath / "source.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 2, 0)
        outputPath = self.directoryPath / "failed.mp4"
        with patch.object(FrameOverlapVideoSampler, "verifyEncodedVideo", side_effect=RuntimeError("verification failed")):
            with self.assertRaisesRegex(RuntimeError, "verification failed"):
                FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(str(sourcePath), str(outputPath), FrameAreaOverlapEstimator(), targetOverlap=1.0, videoCodec="mp4v")
        self.assertFalse(outputPath.exists())
        self.assertFalse(outputPath.with_suffix(".overlap.json").exists())
        self.assertEqual(list(self.directoryPath.glob(".failed.*.mp4")), [])

    def testSerializationFailurePreservesExistingVideoAndMetadata(self) -> None:
        sourcePath = self.directoryPath / "source.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 2, 0)
        outputPath = self.directoryPath / "preserved.mp4"
        metadataPath = outputPath.with_suffix(".overlap.json")
        outputPath.write_bytes(b"previous video")
        metadataPath.write_text("previous metadata")
        cameraIntrinsics = {"width": 160, "height": 120, "fx": 160, "fy": 160, "cx": 80, "cy": 60, "unsupportedExtra": object()}
        with self.assertRaises(TypeError):
            FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
                str(sourcePath), str(outputPath), FrameAreaOverlapEstimator(), targetOverlap=1.0,
                videoCodec="mp4v", cameraIntrinsics=cameraIntrinsics, overwriteOutputs=True,
            )
        self.assertEqual(outputPath.read_bytes(), b"previous video")
        self.assertEqual(metadataPath.read_text(), "previous metadata")
        self.assertEqual(list(self.directoryPath.glob(".preserved.*")), [])

    def testAutoCodecFallbackIsRecorded(self) -> None:
        sourcePath = self.directoryPath / "source.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 2, 0)
        with patch("Helpers.frame_overlap_video_sampler.shutil.which", return_value=None):
            samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
                str(sourcePath), str(self.directoryPath / "fallback.mp4"), FrameAreaOverlapEstimator(), targetOverlap=1.0,
            )
        metadata = json.loads(Path(samplingResult["metadataFilePath"]).read_text())
        self.assertEqual(metadata["videoCodec"], "mp4v")
        self.assertTrue(metadata["warnings"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe unavailable")
    def testH264EncodingProducesYuv420pAtRequestedSizeAndRate(self) -> None:
        sourcePath = self.directoryPath / "source.mp4"
        SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(str(sourcePath), 160, 120, 3, 0)
        samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
            str(sourcePath), str(self.directoryPath / "h264.mp4"), FrameAreaOverlapEstimator(), targetOverlap=1.0, videoCodec="h264",
        )
        verification = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames", "-of", "json", samplingResult["outputVideoFilePath"],
        ], check=True, capture_output=True, text=True)
        videoStream = json.loads(verification.stdout)["streams"][0]
        self.assertEqual([videoStream[fieldName] for fieldName in ("codec_name", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames")], ["h264", "yuv420p", 480, 360, "5/1", "3"])


if __name__ == "__main__":
    unittest.main()
