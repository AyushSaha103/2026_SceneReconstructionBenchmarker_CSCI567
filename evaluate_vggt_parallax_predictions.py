"""Score saved VGGT parallax predictions against ground truth and draw the sweep across all sets."""

from __future__ import annotations

from pathlib import Path

from Helpers.replica_cad_parallax_set_reader import ReplicaCadParallaxSetReader
from Helpers.vggt_frame_batch_inference_runner import VggtFrameBatchInferenceRunner
from Helpers.vggt_reconstruction_evaluator import VggtReconstructionEvaluator

# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
PARALLAX_EXAMPLES_DIR = BASE_DIR / "ReplicaCAD_Parallax_Handoff" / "Examples"
# Written by run_vggt_parallax_set_inference.py (or the Colab notebook): <view>/<baseline>/vggt_predictions_batch_<i>.npz
PREDICTIONS_DIRECTORY = BASE_DIR / "Outputs" / "vggt_parallax_predictions"
PREDICTED_CLOUD_CONFIDENCE_KEEP_PERCENTILE = 50.0
OUTPUT_DIRECTORY = BASE_DIR / "Outputs" / "vggt_parallax_evaluation"


def evaluateVggtParallaxPredictions() -> None:
    """Evaluate every set with saved predictions into its own folder, then write the sweep across sets."""
    setPredictionDirectories = sorted(
        predictionFilePath.parent for predictionFilePath in PREDICTIONS_DIRECTORY.glob("*/*/vggt_predictions_batch_0.npz")
    )
    if len(setPredictionDirectories) == 0:
        raise FileNotFoundError(f"No saved predictions under {PREDICTIONS_DIRECTORY}. Run run_vggt_parallax_set_inference.py first.")
    metricsJsonFilePaths = []
    for setPredictionDirectory in setPredictionDirectories:
        parallaxSetName = setPredictionDirectory.relative_to(PREDICTIONS_DIRECTORY).as_posix()
        setDirectoryPath = str(PARALLAX_EXAMPLES_DIR / parallaxSetName)
        ReplicaCadParallaxSetReader.verifyParallaxSetFolder(setDirectoryPath)
        predictionFilePaths = sorted(
            setPredictionDirectory.glob("vggt_predictions_batch_*.npz"),
            key=lambda predictionFilePath: int(predictionFilePath.stem.rsplit("_", 1)[1]),
        )
        predictionBatches = [VggtFrameBatchInferenceRunner.loadVggtPredictionBatch(str(predictionFilePath)) for predictionFilePath in predictionFilePaths]
        for predictionBatch in predictionBatches:
            VggtFrameBatchInferenceRunner.verifyPredictionBatchMatchesSetFrames(predictionBatch, setDirectoryPath)
        frameIndexBatches = [predictionBatch["frameIndices"] for predictionBatch in predictionBatches]
        setOutputDirectory = OUTPUT_DIRECTORY / parallaxSetName
        for batchIndex, predictionBatch in enumerate(predictionBatches):
            VggtFrameBatchInferenceRunner.writeDepthUnprojectedPointCloudToPly(
                predictionBatch, str(setOutputDirectory / f"predicted_depth_points_batch_{batchIndex}.ply"), PREDICTED_CLOUD_CONFIDENCE_KEEP_PERCENTILE
            )
        # Ground truth is written for the first batch's frames, in its first camera frame; every set is one batch.
        evaluationManifestPath = ReplicaCadParallaxSetReader.writeEvaluationManifest(setDirectoryPath, str(setOutputDirectory), frameIndexBatches[0])
        VggtReconstructionEvaluator.evaluateVggtPredictionBatches(frameIndexBatches, evaluationManifestPath, predictionBatches, str(setOutputDirectory))
        metricsJsonFilePaths.append(str(setOutputDirectory / "metrics.json"))
        print(f"Scored {parallaxSetName} -> {setOutputDirectory}")
    sweepResult = VggtReconstructionEvaluator.writeMetricSweep(metricsJsonFilePaths, str(OUTPUT_DIRECTORY / "sweep"))
    print(sweepResult["summaryText"])


if __name__ == "__main__":
    evaluateVggtParallaxPredictions()
