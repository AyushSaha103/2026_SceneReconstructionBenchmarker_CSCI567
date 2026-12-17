"""Time VGGT on constant-interval batches and write Chamfer distances."""

from __future__ import annotations

import time
from pathlib import Path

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
VGGT_MODEL_ID = "facebook/VGGT-1B"
OUTPUT_DIRECTORY = BASE_DIR / "Outputs" / "vggt_evaluation"


def runVggtBatchReconstructionEvaluation() -> None:
    """Load VGGT once on CPU, time each batch, and write the evaluation folder."""
    if RECONSTRUCTED_BATCH_COUNT <= 0:
        raise ValueError(f"RECONSTRUCTED_BATCH_COUNT must be positive, got {RECONSTRUCTED_BATCH_COUNT}")
    if not Path(MP4_VIDEO_PATH).exists():
        raise FileNotFoundError(f"Missing MP4 in {SCENE_DIR}. Place the scene video at {MP4_VIDEO_PATH}.")

    sampledRgbFrames, sampledFrameIndices = ConstantIntervalVideoFrameSampler.sampleVideoFramesAtConstantInterval(MP4_VIDEO_PATH, TARGET_FPS)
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
        inferenceStartedAt = time.perf_counter()
        vggtOutputs = VggtBatchSceneReconstructor.runVggtInferenceOnFrameBatch(rgbFrameBatch, vggtModel)
        inferenceSeconds = time.perf_counter() - inferenceStartedAt
        print(f"Batch {batchIndex}: inference {inferenceSeconds:.2f}s.")
        vggtPredictionBatches.append({"vggtOutputs": vggtOutputs})

    evaluationResult = VggtReconstructionEvaluator.evaluateVggtPredictionBatches(
        frameIndexBatches,
        FORMATTED_DATASET_FILE_PATH,
        vggtPredictionBatches,
        str(OUTPUT_DIRECTORY),
        referenceBatchIndex=REFERENCE_BATCH_INDEX,
    )
    for metricRow in evaluationResult["metricRows"]:
        batchRole = "reference" if metricRow["isReferenceIdentity"] else "scored"
        print(
            f"Batch {metricRow['batchIndex']} ({batchRole}): "
            f"symmetric Chamfer {metricRow['symmetricChamferDistance']:.4g}"
        )
    print(f"Wrote {evaluationResult['outputDirectoryPath']}")


if __name__ == "__main__":
    runVggtBatchReconstructionEvaluation()
