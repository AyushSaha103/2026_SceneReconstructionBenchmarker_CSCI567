"""Teammate entry point: choose an ETH3D dataset and target overlap fraction.

Python usage:
    from sample_eth3d_frames import sampleEth3dFrames
    result = sampleEth3dFrames('delivery_area', 0.8)

Run this file directly after editing the grouped globals below. Fractions are
in [0,1], so 0.8 means 80%. Images, per-frame cloud views and their combined
reference are produced in one staged experiment folder.
"""

from pathlib import Path

import cv2
import torch

from Helpers.eth3d_frame_sampler import Eth3dFrameSampler
from Helpers.point_cloud_visibility import PointCloudVisibility
from Helpers.roma_depth_overlap_scorer import RomaDepthOverlapScorer
from Helpers.selected_frame_point_cloud_extractor import SelectedFramePointCloudExtractor


# --- Global Configuration Parameters (No CLI Args) ---
REPO_ROOT = Path(__file__).resolve().parents[1]
NORMALIZED_DATASET_ROOT = REPO_ROOT / "overlap_dataset_generation_deliverable/Datasets/Normalized/ETH3D"
DATASET_NAME = "delivery_area"
TARGET_OVERLAP = 0.8
OVERLAP_TOLERANCE = 0.03
REQUIRE_TARGET_TOLERANCE = True
OUTPUT_DIRECTORY = None  # Automatic scene/target name, with a numbered suffix if needed.
MAX_SOURCE_FRAME_COUNT = None  # Optional bounded trial; None scans the whole stream.
SOURCE_CLOUD_KEY = "evaluationPointCloud"  # Or "pointCloud" for the full clean scan.
MIN_VISIBLE_FRAME_COUNT = 1
EXPORT_PER_FRAME_POINT_CLOUDS = False  # Exact compact index views are always exported.
SCORER_PARAMETERS = {"pixelSampleStride": 4, "relativeDepthErrorThreshold": 0.05,
                     "minValidDepthFraction": 0.3, "minAssessableFraction": 0.8}
VISIBILITY_PARAMETERS = {"absoluteToleranceMeters": 0.02, "relativeTolerance": 0.01}
EXTRACTION_PARAMETERS = {"pointChunkSize": 250_000, "maxDepthMemoryBytes": 1024**3, "previewPointCount": 12_000}


def sampleEth3dFrames(dataset, targetOverlap, outputDirectory=None, *, overlapTolerance=OVERLAP_TOLERANCE,
                      requireTargetTolerance=REQUIRE_TARGET_TOLERANCE, maxSourceFrameCount=None,
                      sourceCloudKey=SOURCE_CLOUD_KEY, minVisibleFrameCount=MIN_VISIBLE_FRAME_COUNT,
                      exportPerFramePointClouds=EXPORT_PER_FRAME_POINT_CLOUDS,
                      scorerParameters=None, visibilityParameters=None, extractionParameters=None):
    """Sample one dataset and return its frames, GT view mappings and combined view.

    dataset accepts one of the five scene names, a packaged scene directory,
    or a normalized camera-4 dataset directory. Resource objects are constructed
    once per call. Relative input/output paths start at REPO_ROOT regardless
    of the working directory. An omitted output path gets a fresh numbered name when
    needed; explicit existing paths cause an error. Native COLMAP is only used
    by the separate formatter.
    """
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    scorer = RomaDepthOverlapScorer(**(SCORER_PARAMETERS if scorerParameters is None else scorerParameters))
    visibility = PointCloudVisibility(**(VISIBILITY_PARAMETERS if visibilityParameters is None else visibilityParameters))
    extractor = SelectedFramePointCloudExtractor(visibility, **(EXTRACTION_PARAMETERS if extractionParameters is None else extractionParameters))
    sampler = Eth3dFrameSampler(NORMALIZED_DATASET_ROOT, scorer, extractor, repositoryRoot=REPO_ROOT)
    datasetDirectory = sampler.resolveDatasetDirectory(dataset)
    if outputDirectory is None:
        sceneName = datasetDirectory.parent.name
        outputName = f"{sceneName}_overlap_{100*targetOverlap:g}pct"
        outputDirectory = REPO_ROOT / "overlap_dataset_generation_deliverable/Outputs" / outputName
        runNumber = 1
        while outputDirectory.exists():
            outputDirectory = REPO_ROOT / "overlap_dataset_generation_deliverable/Outputs" / f"{outputName}_run_{runNumber}"
            runNumber += 1
    return sampler.sampleFramesWithPointCloudViews(datasetDirectory, targetOverlap, outputDirectory,
                                                  overlapTolerance, requireTargetTolerance,
                                                  maxSourceFrameCount, sourceCloudKey,
                                                  minVisibleFrameCount, exportPerFramePointClouds)


if __name__ == "__main__":
    sampleEth3dFrames(DATASET_NAME, TARGET_OVERLAP, OUTPUT_DIRECTORY,
                     maxSourceFrameCount=MAX_SOURCE_FRAME_COUNT)
