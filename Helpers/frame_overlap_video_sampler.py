"""Select video frames by retained reference area and encode an auditable MP4."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Any, Iterator
from uuid import uuid4

import cv2
import numpy as np

from .frame_area_overlap_estimator import FrameAreaOverlapEstimator


class FrameOverlapVideoSampler:
    """Offline, single-threaded sampling with bounded image buffering."""

    @staticmethod
    def selectVideoFramesAtTargetOverlap(
        videoCapture: cv2.VideoCapture,
        overlapEstimator: FrameAreaOverlapEstimator,
        targetOverlap: float,
        overlapTolerance: float,
        sourceFps: float,
        selectionSummary: dict[str, Any],
    ) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
        """Yield selected BGR frames and records; inspect every source frame.

        Choose the first estimate within tolerance, otherwise the closest of
        the two consecutive frames bracketing the first downward crossing.
        An unreliable fit starts a new segment and is not a target match.
        """
        sourceFrameIndex, keyframeIndex, segmentIndex = -1, -1, 0
        previousCandidate = None
        pendingCandidate = None
        lastSourceTimestamp = -1.0
        sourceShape = None
        while True:
            if pendingCandidate is None:
                frameReadOk, candidateBgrFrame = videoCapture.read()
                if not frameReadOk:
                    break
                if sourceShape is None:
                    sourceShape = candidateBgrFrame.shape
                    selectionSummary["sourceWidth"] = sourceShape[1]
                    selectionSummary["sourceHeight"] = sourceShape[0]
                elif candidateBgrFrame.shape != sourceShape:
                    raise ValueError("Source video frame dimensions changed during decoding.")
                sourceFrameIndex += 1
                selectionSummary["sourceFrameCount"] += 1
                decoderTimestamp = videoCapture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                timestampBasis = "decoder"
                if not np.isfinite(decoderTimestamp) or decoderTimestamp <= lastSourceTimestamp:
                    decoderTimestamp = sourceFrameIndex / sourceFps
                    timestampBasis = "nominalFps"
                lastSourceTimestamp = decoderTimestamp
                candidate = (sourceFrameIndex, decoderTimestamp, timestampBasis, candidateBgrFrame)
            else:
                candidate = pendingCandidate
                pendingCandidate = None
            candidateIndex, candidateTimestamp, timestampBasis, candidateBgrFrame = candidate
            overlapEstimate = None
            if keyframeIndex < 0:
                selectionReason = "firstFrame"
            elif targetOverlap == 1.0:
                selectionReason = "keepAll"
            else:
                overlapEstimate = overlapEstimator.estimateCandidateOverlap(candidateBgrFrame)
                if overlapEstimate["overlapFraction"] is None:
                    selectionReason = "unreliableReset"
                    segmentIndex += 1
                elif abs(overlapEstimate["overlapFraction"] - targetOverlap) <= overlapTolerance:
                    selectionReason = "targetWithinTolerance"
                elif overlapEstimate["overlapFraction"] < targetOverlap:
                    selectionReason = "targetCrossingOutsideTolerance"
                    if previousCandidate is not None:
                        previousFrame, previousEstimate = previousCandidate
                        if abs(previousEstimate["overlapFraction"] - targetOverlap) < abs(overlapEstimate["overlapFraction"] - targetOverlap):
                            # Keep one lookahead frame. Re-track it from the newly selected
                            # anchor so neither its pixels nor its tracking step are lost.
                            pendingCandidate = candidate
                            candidate = previousFrame
                            candidateIndex, candidateTimestamp, timestampBasis, candidateBgrFrame = candidate
                            overlapEstimate = previousEstimate
                else:
                    previousCandidate = (candidate, overlapEstimate)
                    continue
            selectionRecord = {
                "sourceFrameIndex": candidateIndex, "sourceTimestampSeconds": candidateTimestamp,
                "sourceTimestampBasis": timestampBasis, "referenceSourceFrameIndex": keyframeIndex if keyframeIndex >= 0 else None,
                "segmentIndex": segmentIndex, "selectionReason": selectionReason,
                "overlapEstimate": overlapEstimate,
                "withinTargetTolerance": (
                    abs(overlapEstimate["overlapFraction"] - targetOverlap) <= overlapTolerance
                    if overlapEstimate is not None and overlapEstimate["overlapFraction"] is not None else None
                ),
            }
            yield candidateBgrFrame, selectionRecord
            keyframeIndex = candidateIndex
            previousCandidate = None
            if targetOverlap != 1.0:
                overlapEstimator.resetKeyframe(candidateBgrFrame)
        selectionSummary["unselectedTailFrameCount"] = max(0, sourceFrameIndex - keyframeIndex)
        selectionSummary["terminationReason"] = "endOfVideo"

    @staticmethod
    def encodeSelectedVideoFrames(
        selectedFrames: Iterator[tuple[np.ndarray, dict[str, Any]]],
        outputVideoFilePath: Path,
        targetFps: float,
        outputWidth: int,
        outputHeight: int,
        videoCodec: str,
        selectionRecords: list[dict[str, Any]],
    ) -> str:
        """Stream unannotated BGR frames to H.264, or explicitly record mp4v use."""
        ffmpegPath = shutil.which("ffmpeg")
        if videoCodec == "h264" and ffmpegPath is None:
            raise RuntimeError("H.264 output requires FFmpeg with libx264 on PATH.")
        useFfmpeg = videoCodec != "mp4v" and ffmpegPath is not None
        encoderProcess, videoWriter = None, None
        with tempfile.TemporaryFile() as encoderErrorFile:
            try:
                if useFfmpeg:
                    encoderProcess = subprocess.Popen([
                        ffmpegPath, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{outputWidth}x{outputHeight}",
                        "-r", str(targetFps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                        "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(outputVideoFilePath),
                    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encoderErrorFile)
                else:
                    videoWriter = cv2.VideoWriter(
                        str(outputVideoFilePath), cv2.VideoWriter_fourcc(*"mp4v"), targetFps, (outputWidth, outputHeight),
                    )
                    if not videoWriter.isOpened():
                        raise RuntimeError("OpenCV could not open the mp4v video encoder.")
                for sourceBgrFrame, selectionRecord in selectedFrames:
                    outputBgrFrame = cv2.resize(sourceBgrFrame, (outputWidth, outputHeight), interpolation=cv2.INTER_AREA)
                    if encoderProcess is not None:
                        encoderProcess.stdin.write(outputBgrFrame.tobytes())
                    else:
                        videoWriter.write(outputBgrFrame)
                    selectionRecord["outputFrameIndex"] = len(selectionRecords)
                    selectionRecords.append(selectionRecord)
                if encoderProcess is not None:
                    encoderProcess.stdin.close()
                    if encoderProcess.wait(timeout=30) != 0:
                        encoderErrorFile.seek(0)
                        raise RuntimeError(f"FFmpeg encoding failed: {encoderErrorFile.read().decode(errors='replace')[-4000:]}")
            except BrokenPipeError as encodingError:
                encoderProcess.wait(timeout=30)
                encoderErrorFile.seek(0)
                raise RuntimeError(f"FFmpeg stopped accepting frames: {encoderErrorFile.read().decode(errors='replace')[-4000:]}") from encodingError
            finally:
                if videoWriter is not None:
                    videoWriter.release()
                if encoderProcess is not None:
                    if encoderProcess.stdin is not None and not encoderProcess.stdin.closed:
                        try:
                            encoderProcess.stdin.close()
                        except BrokenPipeError:
                            pass
                    if encoderProcess.poll() is None:
                        encoderProcess.kill()
                    encoderProcess.wait(timeout=30)
        if not selectionRecords:
            raise ValueError("Input video contained no decodable frames.")
        return "h264" if useFfmpeg else "mp4v"

    @staticmethod
    def verifyEncodedVideo(
        outputVideoFilePath: Path, expectedFrameCount: int, targetFps: float, outputWidth: int, outputHeight: int,
    ) -> dict[str, Any]:
        """Decode the complete output to verify frame count, dimensions, and FPS."""
        verificationCapture = cv2.VideoCapture(str(outputVideoFilePath))
        try:
            if not verificationCapture.isOpened():
                raise RuntimeError("Encoded video could not be reopened.")
            encodedFps = verificationCapture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(encodedFps) or abs(encodedFps - targetFps) > 0.01:
                raise RuntimeError(f"Unexpected output FPS: {encodedFps}; expected {targetFps}.")
            decodedFrameCount = 0
            while True:
                frameReadOk, decodedFrame = verificationCapture.read()
                if not frameReadOk:
                    break
                if decodedFrame.shape[:2] != (outputHeight, outputWidth):
                    raise RuntimeError("Encoded frame dimensions do not match the requested size.")
                decodedFrameCount += 1
            if decodedFrameCount != expectedFrameCount:
                raise RuntimeError(f"Decoded {decodedFrameCount} frames; expected {expectedFrameCount}.")
            return {"decodedFrameCount": decodedFrameCount, "fps": encodedFps, "width": outputWidth, "height": outputHeight}
        finally:
            verificationCapture.release()

    @staticmethod
    def sampleVideoFramesAtTargetOverlap(
        videoMp4FilePath: str,
        outputVideoFilePath: str,
        overlapEstimator: FrameAreaOverlapEstimator,
        targetOverlap: float = 0.8,
        overlapTolerance: float = 0.03,
        targetFps: float = 5.0,
        outputWidth: int = 480,
        outputHeight: int = 360,
        videoCodec: str = "auto",
        cameraIntrinsics: dict[str, Any] | None = None,
        overwriteOutputs: bool = False,
        randomSeed: int = 567,
    ) -> dict[str, str | int]:
        """Write an MP4 and JSON sidecars; return paths, never an open capture.

        Intrinsics, if supplied, use the existing full_resolution dictionary
        schema. They are rescaled for the output, not used to estimate overlap.
        Source timestamps describe capture time; output FPS describes playback.
        """
        if not np.isfinite(targetOverlap) or not 0 <= targetOverlap <= 1:
            raise ValueError("targetOverlap must be in [0, 1].")
        if not np.isfinite(overlapTolerance) or not 0 <= overlapTolerance < 1:
            raise ValueError("overlapTolerance must be in [0, 1).")
        if not np.isfinite(targetFps) or targetFps <= 0:
            raise ValueError("targetFps must be finite and positive.")
        if any(not isinstance(dimension, int) or dimension < 2 or dimension % 2 for dimension in (outputWidth, outputHeight)):
            raise ValueError("Output dimensions must be positive even integers for yuv420p compatibility.")
        if videoCodec not in ("auto", "h264", "mp4v"):
            raise ValueError("videoCodec must be 'auto', 'h264', or 'mp4v'.")
        if not isinstance(randomSeed, int) or not -(2**31) <= randomSeed < 2**31:
            raise ValueError("randomSeed must be a signed 32-bit integer for OpenCV.")
        cv2.setRNGSeed(randomSeed)
        sourcePath, outputPath = Path(videoMp4FilePath).resolve(), Path(outputVideoFilePath).resolve()
        if not sourcePath.is_file():
            raise FileNotFoundError(sourcePath)
        if outputPath == sourcePath or outputPath.suffix.lower() != ".mp4":
            raise ValueError("Choose a separate .mp4 output path.")
        metadataPath = outputPath.with_suffix(".overlap.json")
        intrinsicsPath = outputPath.with_suffix(".camera_intrinsics.json")
        outputPaths = [outputPath, metadataPath] + ([intrinsicsPath] if cameraIntrinsics is not None else [])
        if not overwriteOutputs and any(filePath.exists() for filePath in outputPaths):
            raise FileExistsError("An output already exists; choose another name or set overwriteOutputs=True.")
        resizedIntrinsics = None
        if cameraIntrinsics is not None:
            calibrationValues = [float(cameraIntrinsics[fieldName]) for fieldName in ("width", "height", "fx", "fy", "cx", "cy")]
            if not np.isfinite(calibrationValues).all() or min(calibrationValues[:4]) <= 0:
                raise ValueError("Intrinsics dimensions and focal lengths must be finite and positive.")
            widthScale, heightScale = outputWidth / calibrationValues[0], outputHeight / calibrationValues[1]
            focalLengthX, focalLengthY = calibrationValues[2] * widthScale, calibrationValues[3] * heightScale
            principalPointX, principalPointY = calibrationValues[4] * widthScale, calibrationValues[5] * heightScale
            resizedIntrinsics = {
                "full_resolution": {"width": outputWidth, "height": outputHeight, "fx": focalLengthX, "fy": focalLengthY,
                    "cx": principalPointX, "cy": principalPointY,
                    "K": [[focalLengthX, 0.0, principalPointX], [0.0, focalLengthY, principalPointY], [0.0, 0.0, 1.0]]},
                "sourceCalibration": cameraIntrinsics,
                "notes": "Rescaled supplied calibration for direct resize; this does not establish ground truth.",
            }
        videoCapture = cv2.VideoCapture(str(sourcePath))
        temporaryVideoPath = outputPath.with_name(f".{outputPath.stem}.{uuid4().hex}.mp4")
        temporaryMetadataPath = temporaryVideoPath.with_suffix(".overlap.json")
        temporaryIntrinsicsPath = temporaryVideoPath.with_suffix(".camera_intrinsics.json")
        try:
            if not videoCapture.isOpened():
                raise RuntimeError(f"Could not open input video: {sourcePath}")
            sourceFps = videoCapture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(sourceFps) or sourceFps <= 0:
                raise ValueError("Input video does not report a valid FPS for timestamp fallback.")
            outputPath.parent.mkdir(parents=True, exist_ok=True)
            selectionSummary = {"sourceFrameCount": 0}
            selectionRecords: list[dict[str, Any]] = []
            selectedFrames = FrameOverlapVideoSampler.selectVideoFramesAtTargetOverlap(
                videoCapture, overlapEstimator, targetOverlap, overlapTolerance, sourceFps, selectionSummary,
            )
            encodedCodec = FrameOverlapVideoSampler.encodeSelectedVideoFrames(
                selectedFrames, temporaryVideoPath, targetFps, outputWidth, outputHeight, videoCodec, selectionRecords,
            )
            verification = FrameOverlapVideoSampler.verifyEncodedVideo(
                temporaryVideoPath, len(selectionRecords), targetFps, outputWidth, outputHeight,
            )
            metadata = {
                "schemaVersion": 1, "sourceVideoFilePath": str(sourcePath), "outputVideoFilePath": str(outputPath),
                "sourceFps": sourceFps, "targetFps": targetFps, "targetOverlap": targetOverlap,
                "overlapTolerance": overlapTolerance, "outputWidth": outputWidth, "outputHeight": outputHeight,
                "randomSeed": randomSeed, "runtimeVersions": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__},
                "resizePolicy": "stretch", "videoCodec": encodedCodec, "estimatorParameters": overlapEstimator.parameters,
                "overlapDefinition": "Directional fraction of keyframe grid cell centers mapped inside candidate by a fitted homography; not ground-truth 3D covisibility.",
                "keepAllPolicy": targetOverlap == 1.0,
                "selectionSummary": {**selectionSummary, "selectedFrameCount": len(selectionRecords),
                    "resetFrameCount": sum(record["selectionReason"] == "unreliableReset" for record in selectionRecords),
                    "outsideToleranceFrameCount": sum(record["withinTargetTolerance"] is False for record in selectionRecords)},
                "verification": verification, "selectedFrames": selectionRecords,
                "cameraIntrinsicsFilePath": str(intrinsicsPath) if resizedIntrinsics is not None else None,
                "warnings": (["FFmpeg unavailable; used mp4v. Verify playback on the target Windows installation."]
                    if videoCodec == "auto" and encodedCodec == "mp4v" else []),
            }
            # Serialize before publishing; the manifest is replaced last. This
            # is not a filesystem transaction across the three output files.
            temporaryMetadataPath.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            if resizedIntrinsics is not None:
                temporaryIntrinsicsPath.write_text(json.dumps(resizedIntrinsics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporaryVideoPath.replace(outputPath)
            if resizedIntrinsics is not None:
                temporaryIntrinsicsPath.replace(intrinsicsPath)
            temporaryMetadataPath.replace(metadataPath)
            return {"outputVideoFilePath": str(outputPath), "metadataFilePath": str(metadataPath),
                "selectedFrameCount": len(selectionRecords),
                **({"cameraIntrinsicsFilePath": str(intrinsicsPath)} if resizedIntrinsics is not None else {})}
        finally:
            videoCapture.release()
            for temporaryPath in (temporaryVideoPath, temporaryMetadataPath, temporaryIntrinsicsPath):
                temporaryPath.unlink(missing_ok=True)
