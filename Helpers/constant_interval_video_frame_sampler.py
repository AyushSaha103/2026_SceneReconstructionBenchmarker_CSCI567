"""Sample video frames at a constant interval and group them into fixed-size batches."""

from __future__ import annotations

import cv2
import numpy as np


class ConstantIntervalVideoFrameSampler:
    """Read an MP4 at a constant frame gap and pack the kept frames into equal batches."""

    @staticmethod
    def sampleVideoFramesAtConstantInterval(videoFilePath: str, targetFps: float) -> list[np.ndarray]:
        """Keep frames at a constant index gap so the sample rate is as close as possible to targetFps.

        Opens videoFilePath with cv2.VideoCapture, reads its native FPS, and uses
        frameStep = max(1, round(nativeFps / targetFps)). A 30 FPS video sampled at
        3 FPS therefore keeps every 10th frame. Returned frames are RGB uint8 arrays
        with shape (H, W, 3).
        """
        if targetFps <= 0.0:
            raise ValueError(f"targetFps must be positive, got {targetFps}")
        videoCapture = cv2.VideoCapture(videoFilePath)
        if not videoCapture.isOpened():
            raise RuntimeError(f"Could not open video file: {videoFilePath}")
        try:
            nativeFps = float(videoCapture.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(nativeFps) or nativeFps <= 0.0:
                raise RuntimeError(f"Video has no valid FPS: {videoFilePath}")
            frameStep = max(1, round(nativeFps / targetFps))
            sampledRgbFrames: list[np.ndarray] = []
            frameIndex = 0
            while True:
                frameReadOk, bgrFrame = videoCapture.read()
                if not frameReadOk or bgrFrame is None:
                    break
                if frameIndex % frameStep == 0:
                    sampledRgbFrames.append(cv2.cvtColor(bgrFrame, cv2.COLOR_BGR2RGB))
                frameIndex += 1
            return sampledRgbFrames
        finally:
            videoCapture.release()

    @staticmethod
    def groupFramesIntoConsecutiveBatches(rgbFrames: list[np.ndarray], batchSize: int = 10) -> list[list[np.ndarray]]:
        """Slice rgbFrames into consecutive, non-overlapping batches of exactly batchSize.

        A trailing remainder shorter than batchSize is dropped so every returned batch
        has the same known length (0..9, 10..19, and so on).
        """
        if batchSize <= 0:
            raise ValueError(f"batchSize must be positive, got {batchSize}")
        return [
            rgbFrames[startIndex:startIndex + batchSize]
            for startIndex in range(0, len(rgbFrames) - batchSize + 1, batchSize)
        ]
