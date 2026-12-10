"""Run VGGT on constant-interval batches from one scene video and print the reconstruction."""

from __future__ import annotations

from pathlib import Path

import torch
from vggt.models.vggt import VGGT

from Helpers.constant_interval_video_frame_sampler import ConstantIntervalVideoFrameSampler
from Helpers.vggt_batch_scene_reconstructor import VggtBatchSceneReconstructor

# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
SCENE_DIR = BASE_DIR / "Inputs" / "GooglePixelVideos" / "9648"
MP4_VIDEO_PATH = str(SCENE_DIR / "9648.mp4")
TARGET_FPS = 3.0
BATCH_SIZE = 10
VGGT_MODEL_ID = "facebook/VGGT-1B"


def runVggtBatchSceneReconstruction() -> None:
    """Load VGGT once on CPU, then reconstruct every full frame batch from the scene video."""
    if not Path(MP4_VIDEO_PATH).exists():
        raise FileNotFoundError(f"Missing MP4 in {SCENE_DIR}. Place the scene video at {MP4_VIDEO_PATH}.")

    sampledRgbFrames = ConstantIntervalVideoFrameSampler.sampleVideoFramesAtConstantInterval(MP4_VIDEO_PATH, TARGET_FPS)
    rgbFrameBatches = ConstantIntervalVideoFrameSampler.groupFramesIntoConsecutiveBatches(sampledRgbFrames, BATCH_SIZE)
    print(f"Sampled {len(sampledRgbFrames)} RGB frames at {TARGET_FPS:g} FPS into {len(rgbFrameBatches)} batches of {BATCH_SIZE}.")
    if len(rgbFrameBatches) == 0:
        raise RuntimeError(f"Need at least {BATCH_SIZE} sampled frames to run one VGGT batch, got {len(sampledRgbFrames)}.")

    print(f"Loading {VGGT_MODEL_ID} on CPU...")
    vggtModel = VGGT.from_pretrained(VGGT_MODEL_ID).to(torch.device("cpu"))
    vggtModel.eval()

    for batchIndex, rgbFrameBatch in enumerate(rgbFrameBatches):
        print(f"Running VGGT on batch {batchIndex} ({len(rgbFrameBatch)} frames)...")
        vggtOutputs = VggtBatchSceneReconstructor.runVggtInferenceOnFrameBatch(rgbFrameBatch, vggtModel)
        print(VggtBatchSceneReconstructor.describeVggtOutputDictionary(vggtOutputs))
        pointCloud = VggtBatchSceneReconstructor.buildColoredPointCloudFromVggtOutputs(vggtOutputs)
        cameraExtrinsicMatrices = VggtBatchSceneReconstructor.extractCameraExtrinsicMatrices(vggtOutputs)
        print(
            f"Batch {batchIndex}: {len(pointCloud.points)} finite colored points, "
            f"{len(cameraExtrinsicMatrices)} camera-to-world poses."
        )


if __name__ == "__main__":
    runVggtBatchSceneReconstruction()
