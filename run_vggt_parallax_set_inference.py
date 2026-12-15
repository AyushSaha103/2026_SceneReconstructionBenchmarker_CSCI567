"""Run VGGT on ReplicaCAD parallax sets and save each set's predictions for later evaluation."""

from __future__ import annotations

from pathlib import Path

import torch

from Helpers.replica_cad_parallax_set_reader import ReplicaCadParallaxSetReader
from Helpers.vggt_frame_batch_inference_runner import VggtFrameBatchInferenceRunner

# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
PARALLAX_EXAMPLES_DIR = BASE_DIR / "ReplicaCAD_Parallax_Handoff" / "Examples"
PARALLAX_VIEW_IDS = ["V02", "V05", "V13", "V24", "V34"]
PARALLAX_BASELINE_FOLDERS = ["baseline_0000mm", "baseline_0250mm", "baseline_0500mm", "baseline_0750mm", "baseline_1000mm"]
PARALLAX_SET_NAMES = [f"{viewId}/{baselineFolder}" for viewId in PARALLAX_VIEW_IDS for baselineFolder in PARALLAX_BASELINE_FOLDERS]
# Every set is ten frames, so one batch holds all of them.
FRAME_INDEX_BATCHES = [list(range(10))]
# Used when the file exists; otherwise VGGT_MODEL_ID is downloaded from Hugging Face.
VGGT_CHECKPOINT_PATH = BASE_DIR / "Models" / "vggt_1b.pt"
VGGT_MODEL_ID = "facebook/VGGT-1B"
# Sets that already have saved predictions are skipped, so an interrupted run resumes where it stopped.
SKIP_SETS_WITH_SAVED_PREDICTIONS = True
PREDICTIONS_DIRECTORY = BASE_DIR / "Outputs" / "vggt_parallax_predictions"


def predictionFilePath(parallaxSetName: str, batchIndex: int) -> Path:
    """Where batch batchIndex of one set's predictions is saved."""
    return PREDICTIONS_DIRECTORY / parallaxSetName / f"vggt_predictions_batch_{batchIndex}.npz"


def runVggtParallaxSetInference() -> None:
    """Load VGGT once, then run and save every set that has no saved predictions yet."""
    # Check every set before loading VGGT, which can mean a 5 GB download.
    for parallaxSetName in PARALLAX_SET_NAMES:
        ReplicaCadParallaxSetReader.verifyParallaxSetFolder(str(PARALLAX_EXAMPLES_DIR / parallaxSetName))
    pendingSetNames = [
        parallaxSetName
        for parallaxSetName in PARALLAX_SET_NAMES
        if not SKIP_SETS_WITH_SAVED_PREDICTIONS
        or not all(predictionFilePath(parallaxSetName, batchIndex).is_file() for batchIndex in range(len(FRAME_INDEX_BATCHES)))
    ]
    if len(pendingSetNames) == 0:
        print(f"All {len(PARALLAX_SET_NAMES)} sets already have saved predictions in {PREDICTIONS_DIRECTORY}.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weightsSource = str(VGGT_CHECKPOINT_PATH) if VGGT_CHECKPOINT_PATH.is_file() else f"Hugging Face {VGGT_MODEL_ID}"
    print(f"Loading VGGT on {device} from {weightsSource}; {len(pendingSetNames)} of {len(PARALLAX_SET_NAMES)} sets to run...")
    vggtModel = VggtFrameBatchInferenceRunner.loadVggtModel(str(VGGT_CHECKPOINT_PATH), VGGT_MODEL_ID, device)

    for setNumber, parallaxSetName in enumerate(pendingSetNames, start=1):
        predictionBatches = VggtFrameBatchInferenceRunner.runVggtInferenceOnFrameBatches(
            FRAME_INDEX_BATCHES, str(PARALLAX_EXAMPLES_DIR / parallaxSetName), vggtModel
        )
        for batchIndex, predictionBatch in enumerate(predictionBatches):
            VggtFrameBatchInferenceRunner.saveVggtPredictionBatch(predictionBatch, str(predictionFilePath(parallaxSetName, batchIndex)))
            print(f"[{setNumber}/{len(pendingSetNames)}] {parallaxSetName} batch {batchIndex}: forward {predictionBatch['forwardSeconds']:.1f}s, saved")
    if device.type == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB")


if __name__ == "__main__":
    runVggtParallaxSetInference()
