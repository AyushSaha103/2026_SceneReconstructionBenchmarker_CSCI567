"""Run VGGT on ReplicaCAD parallax sets and score each set with the VGGT reconstruction evaluator."""

from __future__ import annotations

from pathlib import Path

import torch

from Helpers.replica_cad_parallax_set_reader import ReplicaCadParallaxSetReader
from Helpers.vggt_frame_batch_inference_runner import VggtFrameBatchInferenceRunner
from Helpers.vggt_reconstruction_evaluator import VggtReconstructionEvaluator

# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
PARALLAX_EXAMPLES_DIR = BASE_DIR / "ReplicaCAD_Parallax_Handoff" / "Examples"
# <view>/<baseline folder>; views V02 V05 V13 V24 V34, baselines 0000mm 0250mm 0500mm 0750mm 1000mm.
PARALLAX_SET_NAMES = ["V02/baseline_0000mm", "V02/baseline_1000mm"]
# Every set is ten frames, so one batch holds all of them.
FRAME_INDEX_BATCHES = [list(range(10))]
# Used when the file exists; otherwise VGGT_MODEL_ID is downloaded from Hugging Face.
VGGT_CHECKPOINT_PATH = BASE_DIR / "Models" / "vggt_1b.pt"
VGGT_MODEL_ID = "facebook/VGGT-1B"
PREDICTED_CLOUD_CONFIDENCE_KEEP_PERCENTILE = 50.0
OUTPUT_DIRECTORY = BASE_DIR / "Outputs" / "vggt_parallax_evaluation"


def runVggtParallaxSetInferenceAndEvaluation() -> None:
    """Load VGGT once, then for each set run inference, save the predicted cloud, and write evaluation outputs."""
    # Check every set before loading VGGT, which can mean a 5 GB download.
    for parallaxSetName in PARALLAX_SET_NAMES:
        ReplicaCadParallaxSetReader.verifyParallaxSetFolder(str(PARALLAX_EXAMPLES_DIR / parallaxSetName))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weightsSource = str(VGGT_CHECKPOINT_PATH) if VGGT_CHECKPOINT_PATH.is_file() else f"Hugging Face {VGGT_MODEL_ID}"
    print(f"Loading VGGT on {device} from {weightsSource}...")
    vggtModel = VggtFrameBatchInferenceRunner.loadVggtModel(str(VGGT_CHECKPOINT_PATH), VGGT_MODEL_ID, device)

    for parallaxSetName in PARALLAX_SET_NAMES:
        setDirectoryPath = str(PARALLAX_EXAMPLES_DIR / parallaxSetName)
        setOutputDirectory = OUTPUT_DIRECTORY / parallaxSetName
        print(f"Running VGGT on {parallaxSetName}...")
        predictionBatches = VggtFrameBatchInferenceRunner.runVggtInferenceOnFrameBatches(FRAME_INDEX_BATCHES, setDirectoryPath, vggtModel)
        for batchIndex, predictionBatch in enumerate(predictionBatches):
            plyFilePath = setOutputDirectory / f"predicted_depth_points_batch_{batchIndex}.ply"
            keptPointCount = VggtFrameBatchInferenceRunner.writeDepthUnprojectedPointCloudToPly(
                predictionBatch, str(plyFilePath), PREDICTED_CLOUD_CONFIDENCE_KEEP_PERCENTILE
            )
            print(f"Batch {batchIndex}: forward {predictionBatch['forwardSeconds']:.1f}s, saved {keptPointCount} points to {plyFilePath}")
        # The evaluator scores every batch against one reference, expressed in the first batch's first camera frame.
        evaluationManifestPath = ReplicaCadParallaxSetReader.writeEvaluationManifest(
            setDirectoryPath, str(setOutputDirectory), FRAME_INDEX_BATCHES[0][0]
        )
        evaluationResult = VggtReconstructionEvaluator.evaluateVggtPredictionBatches(
            FRAME_INDEX_BATCHES, evaluationManifestPath, predictionBatches, str(setOutputDirectory)
        )
        print(evaluationResult["resultsSummaryText"])


if __name__ == "__main__":
    runVggtParallaxSetInferenceAndEvaluation()
