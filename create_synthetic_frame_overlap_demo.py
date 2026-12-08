"""Create a repeatable input and demonstrate overlap targets without team assets."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from Helpers.frame_area_overlap_estimator import FrameAreaOverlapEstimator
from Helpers.frame_overlap_video_sampler import FrameOverlapVideoSampler
from Helpers.synthetic_overlap_video_generator import SyntheticOverlapVideoGenerator


BASE_DIR = Path(__file__).resolve().parent
INPUT_VIDEO_PATH = BASE_DIR / "Inputs" / "SyntheticOverlap" / "translated_texture.mp4"
OUTPUT_DIR = BASE_DIR / "Outputs" / "FrameOverlap" / "Demo"
TARGET_OVERLAPS = (1.0, 0.8, 0.5)
SOURCE_FRAME_COUNT = 241
TRANSLATION_PIXELS_PER_FRAME = 4
RANDOM_SEED = 567
TARGET_FPS = 5.0
OUTPUT_WIDTH, OUTPUT_HEIGHT = 480, 360
OVERLAP_TOLERANCE = 0.01


def createSyntheticFrameOverlapDemo() -> None:
    """Create known-motion footage and print analytic errors for selected pairs."""
    cv2.setRNGSeed(RANDOM_SEED)
    sourceResult = SyntheticOverlapVideoGenerator.createTranslatedTextureVideo(
        str(INPUT_VIDEO_PATH), frameCount=SOURCE_FRAME_COUNT,
        translationPixelsPerFrame=TRANSLATION_PIXELS_PER_FRAME, randomSeed=RANDOM_SEED,
    )
    cameraIntrinsics = json.loads(Path(sourceResult["cameraIntrinsicsFilePath"]).read_text(encoding="utf-8"))["full_resolution"]
    for targetOverlap in TARGET_OVERLAPS:
        samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
            str(INPUT_VIDEO_PATH), str(OUTPUT_DIR / f"translated_texture_overlap_{targetOverlap:g}.mp4"),
            FrameAreaOverlapEstimator(), targetOverlap=targetOverlap, overlapTolerance=OVERLAP_TOLERANCE,
            targetFps=TARGET_FPS, outputWidth=OUTPUT_WIDTH, outputHeight=OUTPUT_HEIGHT,
            cameraIntrinsics=cameraIntrinsics, overwriteOutputs=True, randomSeed=RANDOM_SEED,
        )
        metadata = json.loads(Path(samplingResult["metadataFilePath"]).read_text(encoding="utf-8"))
        analyticErrors = []
        for selectionRecord in metadata["selectedFrames"]:
            overlapEstimate = selectionRecord["overlapEstimate"]
            if overlapEstimate is not None and overlapEstimate["overlapFraction"] is not None:
                indexGap = selectionRecord["sourceFrameIndex"] - selectionRecord["referenceSourceFrameIndex"]
                analyticOverlap = max(0.0, 1.0 - indexGap * TRANSLATION_PIXELS_PER_FRAME / OUTPUT_WIDTH)
                analyticErrors.append(abs(overlapEstimate["overlapFraction"] - analyticOverlap))
        print(json.dumps({**samplingResult, "targetOverlap": targetOverlap,
            "selectionSummary": metadata["selectionSummary"],
            "maximumAnalyticOverlapError": max(analyticErrors) if analyticErrors else None}, indent=2))


if __name__ == "__main__":
    createSyntheticFrameOverlapDemo()
