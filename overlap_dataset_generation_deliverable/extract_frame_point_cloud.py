"""Extract the independent reference points visible in one canonical image."""

from pathlib import Path

import cv2

from Helpers.point_cloud_visibility import PointCloudVisibility
from Helpers.selected_frame_point_cloud_extractor import SelectedFramePointCloudExtractor


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIRECTORY = REPO_ROOT / "overlap_dataset_generation_deliverable/Datasets/Normalized/ETH3D/delivery_area/camera_4"
FRAME_NUMBER = 0
OUTPUT_DIRECTORY = None  # Automatic fresh folder; explicit existing paths stay protected.
SOURCE_CLOUD_KEY = "evaluationPointCloud"
VISIBILITY_PARAMETERS = {"absoluteToleranceMeters": 0.02, "relativeTolerance": 0.01}


def extractFramePointCloud(datasetDirectory, frameNumber, outputDirectory=None, *,
                            sourceCloudKey=SOURCE_CLOUD_KEY, visibilityParameters=None):
    """Return one image's GT view; relative input/output paths start at REPO_ROOT."""
    cv2.setNumThreads(1)
    datasetDirectory = (REPO_ROOT / datasetDirectory).resolve()
    if outputDirectory is None:
        outputName = f"{datasetDirectory.parent.name}_frame_{frameNumber:06d}"
        outputDirectory = REPO_ROOT / "overlap_dataset_generation_deliverable/Outputs" / outputName
        runNumber = 1
        while outputDirectory.exists():
            outputDirectory = REPO_ROOT / "overlap_dataset_generation_deliverable/Outputs" / f"{outputName}_run_{runNumber}"
            runNumber += 1
    outputDirectory = (REPO_ROOT / outputDirectory).resolve()
    visibility = PointCloudVisibility(**(VISIBILITY_PARAMETERS if visibilityParameters is None else visibilityParameters))
    return SelectedFramePointCloudExtractor(visibility).extractFrameView(
        datasetDirectory, frameNumber, outputDirectory, sourceCloudKey, exportPointCloud=True)


if __name__ == "__main__":
    extractFramePointCloud(DATASET_DIRECTORY, FRAME_NUMBER, OUTPUT_DIRECTORY)
