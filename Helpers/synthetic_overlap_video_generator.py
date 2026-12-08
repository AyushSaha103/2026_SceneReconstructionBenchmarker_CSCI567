"""Generate repeatable planar-motion footage with analytic image-area overlap."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class SyntheticOverlapVideoGenerator:
    """A textured planar image translated behind a fixed-size image window."""

    @staticmethod
    def createTranslatedTextureVideo(
        videoFilePath: str, frameWidth: int = 480, frameHeight: int = 360,
        frameCount: int = 241, translationPixelsPerFrame: int = 4,
        sourceFps: float = 30.0, randomSeed: int = 567,
    ) -> dict[str, str]:
        """Write an MP4, pinhole calibration, and analytic translation metadata.

        This checks planar image overlap and encoding, not general 3D covisibility.
        Zero translation produces a static-video control.
        """
        if frameCount < 1 or min(frameWidth, frameHeight) < 32 or frameWidth % 2 or frameHeight % 2:
            raise ValueError("Require positive frame count and even image dimensions >= 32.")
        if translationPixelsPerFrame < 0 or not np.isfinite(sourceFps) or sourceFps <= 0:
            raise ValueError("Require nonnegative translation and positive finite source FPS.")
        videoPath = Path(videoFilePath).resolve()
        videoPath.parent.mkdir(parents=True, exist_ok=True)
        randomGenerator = np.random.default_rng(randomSeed)
        textureWidth = frameWidth + (frameCount - 1) * translationPixelsPerFrame
        textureImage = randomGenerator.integers(40, 215, (frameHeight, textureWidth, 3), dtype=np.uint8)
        textureImage = cv2.GaussianBlur(textureImage, (3, 3), 0)
        for _ in range(max(100, textureWidth * frameHeight // 500)):
            circleCenter = (int(randomGenerator.integers(textureWidth)), int(randomGenerator.integers(frameHeight)))
            circleColor = tuple(int(value) for value in randomGenerator.integers(0, 256, 3))
            cv2.circle(textureImage, circleCenter, int(randomGenerator.integers(3, 12)), circleColor, -1)
        videoWriter = cv2.VideoWriter(str(videoPath), cv2.VideoWriter_fourcc(*"mp4v"), sourceFps, (frameWidth, frameHeight))
        if not videoWriter.isOpened():
            raise RuntimeError("Could not create synthetic mp4v source video.")
        try:
            for sourceFrameIndex in range(frameCount):
                columnOffset = sourceFrameIndex * translationPixelsPerFrame
                videoWriter.write(textureImage[:, columnOffset:columnOffset + frameWidth])
        finally:
            videoWriter.release()
        calibrationPath = videoPath.parent / "camera_intrinsics.json"
        calibrationPath.write_text(json.dumps({"full_resolution": {
            "width": frameWidth, "height": frameHeight, "fx": float(frameWidth), "fy": float(frameWidth),
            "cx": frameWidth / 2.0, "cy": frameHeight / 2.0,
        }}, indent=2) + "\n", encoding="utf-8")
        truthPath = videoPath.with_suffix(".planar_truth.json")
        truthPath.write_text(json.dumps({
            "frameWidth": frameWidth, "frameHeight": frameHeight, "frameCount": frameCount,
            "sourceFps": sourceFps, "translationPixelsPerFrame": translationPixelsPerFrame, "randomSeed": randomSeed,
            "overlapFormula": "max(0, 1 - abs(candidateIndex - referenceIndex) * translationPixelsPerFrame / frameWidth)",
            "homographyFormula": "[[1, 0, -(candidateIndex-referenceIndex)*translationPixelsPerFrame], [0, 1, 0], [0, 0, 1]]",
            "scope": "Planar analytic image motion only; not simulator depth/pose ground truth for a general 3D scene.",
        }, indent=2) + "\n", encoding="utf-8")
        return {"videoFilePath": str(videoPath), "cameraIntrinsicsFilePath": str(calibrationPath), "planarTruthFilePath": str(truthPath)}
