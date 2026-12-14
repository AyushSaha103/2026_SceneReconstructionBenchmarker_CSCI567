"""Time VGGT on constant-interval batches and write reconstruction metrics and figures."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from vggt.models.vggt import VGGT

from Helpers.constant_interval_video_frame_sampler import ConstantIntervalVideoFrameSampler
from Helpers.vggt_batch_scene_reconstructor import VggtBatchSceneReconstructor
from Helpers.vggt_reconstruction_evaluator import VggtReconstructionEvaluator

# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
SCENE_DIR = BASE_DIR / "Inputs" / "GooglePixelVideos" / "9648"
MP4_VIDEO_PATH = str(SCENE_DIR / "9648.mp4")
FORMATTED_DATASET_FILE_PATH = str(SCENE_DIR)
TARGET_FPS = 3.0
BATCH_SIZE = 10
RECONSTRUCTED_BATCH_COUNT = 2
REFERENCE_BATCH_INDEX = 0
# Fraction in [0, 1] from Connor's overlap clips. None leaves the column empty.
# Re-running other clips into OUTPUT_DIRECTORY accumulates rows and redraws the curves.
OVERLAP_FRACTION = None
VGGT_MODEL_ID = "facebook/VGGT-1B"
OUTPUT_DIRECTORY = BASE_DIR / "Outputs" / "vggt_evaluation"


def frameStepForTargetFps(videoFilePath: str, targetFps: float) -> int:
    """Match ConstantIntervalVideoFrameSampler: frameStep = max(1, round(nativeFps / targetFps))."""
    if targetFps <= 0.0:
        raise ValueError(f"targetFps must be positive, got {targetFps}")
    videoCapture = cv2.VideoCapture(videoFilePath)
    if not videoCapture.isOpened():
        raise RuntimeError(f"Could not open video file: {videoFilePath}")
    try:
        nativeFps = float(videoCapture.get(cv2.CAP_PROP_FPS))
    finally:
        videoCapture.release()
    if not np.isfinite(nativeFps) or nativeFps <= 0.0:
        raise RuntimeError(f"Video has no valid FPS: {videoFilePath}")
    return max(1, round(nativeFps / targetFps))


def runVggtBatchReconstructionEvaluation() -> None:
    """Load VGGT once on CPU, time each batch, and write the evaluation folder."""
    if RECONSTRUCTED_BATCH_COUNT <= 0:
        raise ValueError(f"RECONSTRUCTED_BATCH_COUNT must be positive, got {RECONSTRUCTED_BATCH_COUNT}")
    if not Path(MP4_VIDEO_PATH).exists():
        raise FileNotFoundError(f"Missing MP4 in {SCENE_DIR}. Place the scene video at {MP4_VIDEO_PATH}.")

    sampledRgbFrames = ConstantIntervalVideoFrameSampler.sampleVideoFramesAtConstantInterval(MP4_VIDEO_PATH, TARGET_FPS)
    frameStep = frameStepForTargetFps(MP4_VIDEO_PATH, TARGET_FPS)
    sampledFrameIndices = [sampledFrameOffset * frameStep for sampledFrameOffset in range(len(sampledRgbFrames))]
    rgbFrameBatches = ConstantIntervalVideoFrameSampler.groupFramesIntoConsecutiveBatches(sampledRgbFrames, BATCH_SIZE)
    frameIndexBatches = [
        sampledFrameIndices[startIndex:startIndex + BATCH_SIZE]
        for startIndex in range(0, len(sampledFrameIndices) - BATCH_SIZE + 1, BATCH_SIZE)
    ]
    print(f"Sampled {len(sampledRgbFrames)} RGB frames at {TARGET_FPS:g} FPS into {len(rgbFrameBatches)} batches of {BATCH_SIZE}.")
    if len(rgbFrameBatches) == 0:
        raise RuntimeError(f"Need at least {BATCH_SIZE} sampled frames to run one VGGT batch, got {len(sampledRgbFrames)}.")
    rgbFrameBatches = rgbFrameBatches[:RECONSTRUCTED_BATCH_COUNT]
    frameIndexBatches = frameIndexBatches[:RECONSTRUCTED_BATCH_COUNT]
    print(f"Evaluating {len(rgbFrameBatches)} batch(es). Reference batch index is {REFERENCE_BATCH_INDEX}.")

    print(f"Loading {VGGT_MODEL_ID} on CPU...")
    vggtModel = VGGT.from_pretrained(VGGT_MODEL_ID).to(torch.device("cpu"))
    vggtModel.eval()

    vggtPredictionBatches = []
    for batchIndex, rgbFrameBatch in enumerate(rgbFrameBatches):
        print(f"Running VGGT on batch {batchIndex} ({len(rgbFrameBatch)} frames)...")
        preprocessStartedAt = time.perf_counter()
        preprocessedFrameTensor = VggtBatchSceneReconstructor.preprocessRgbFrameBatchForVggt(rgbFrameBatch)
        preprocessSeconds = time.perf_counter() - preprocessStartedAt
        forwardStartedAt = time.perf_counter()
        vggtOutputs = VggtBatchSceneReconstructor.runVggtForwardOnPreprocessedFrameTensor(preprocessedFrameTensor, vggtModel)
        forwardSeconds = time.perf_counter() - forwardStartedAt
        postprocessStartedAt = time.perf_counter()
        pointCloud = VggtBatchSceneReconstructor.buildColoredPointCloudFromVggtOutputs(vggtOutputs)
        cameraExtrinsicMatrices = VggtBatchSceneReconstructor.extractCameraExtrinsicMatrices(vggtOutputs)
        postprocessSeconds = time.perf_counter() - postprocessStartedAt
        print(
            f"Batch {batchIndex}: {len(pointCloud.points)} finite colored points, "
            f"{len(cameraExtrinsicMatrices)} poses, "
            f"preprocess {preprocessSeconds:.2f}s, forward {forwardSeconds:.2f}s, postprocess {postprocessSeconds:.2f}s."
        )
        vggtPredictionBatches.append({
            "vggtOutputs": vggtOutputs,
            "preprocessSeconds": preprocessSeconds,
            "forwardSeconds": forwardSeconds,
            "postprocessSeconds": postprocessSeconds,
            "overlapFraction": OVERLAP_FRACTION,
        })

    evaluationResult = VggtReconstructionEvaluator.evaluateVggtPredictionBatches(
        frameIndexBatches,
        FORMATTED_DATASET_FILE_PATH,
        vggtPredictionBatches,
        str(OUTPUT_DIRECTORY),
        referenceBatchIndex=REFERENCE_BATCH_INDEX,
    )
    print(evaluationResult["resultsSummaryText"])
    print(f"Wrote {evaluationResult['outputDirectoryPath']}")


if __name__ == "__main__":
    runVggtBatchReconstructionEvaluation()
