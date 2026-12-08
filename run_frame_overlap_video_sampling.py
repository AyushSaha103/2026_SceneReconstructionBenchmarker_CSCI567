"""Configure and run offline frame-area overlap sampling without CLI arguments."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from Helpers.frame_area_overlap_estimator import FrameAreaOverlapEstimator
from Helpers.frame_overlap_video_sampler import FrameOverlapVideoSampler


# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
INPUT_VIDEO_PATH = BASE_DIR / "Inputs" / "GooglePixelVideos" / "9648" / "9648.mp4"
CAMERA_INTRINSICS_PATH = INPUT_VIDEO_PATH.parent / "camera_intrinsics.json"  # Set to None if unavailable.
OUTPUT_DIR = BASE_DIR / "Outputs" / "FrameOverlap"
TARGET_OVERLAP = 0.8
OVERLAP_TOLERANCE = 0.03
TARGET_FPS = 5.0
OUTPUT_WIDTH, OUTPUT_HEIGHT = 480, 360
FLOW_METHOD = "pyrlk"  # "pyrlk" or optional "xfeat".
VIDEO_CODEC = "auto"  # FFmpeg/libx264 when available, otherwise OpenCV/mp4v.
OVERWRITE_OUTPUTS = False
RANDOM_SEED = 567
ESTIMATOR_PARAMETERS = {
    "maxFeatureCount": 1200, "minMatchCount": 12, "minInlierRatio": 0.6,
    "minInlierAreaFraction": 0.04, "ransacThresholdPixels": 2.5,
    "maxMedianReprojectionErrorPixels": 2.0, "forwardBackwardThresholdPixels": 1.5,
    "gridSampleStride": 4,
}
XFEAT_REPOSITORY_DIR = BASE_DIR / "Models" / "XFeat"
XFEAT_WEIGHTS_PATH = XFEAT_REPOSITORY_DIR / "weights" / "xfeat.pt"


def runFrameOverlapVideoSampling() -> None:
    """Load configuration and optional resources once, then sample the video."""
    cv2.setRNGSeed(RANDOM_SEED)
    xFeatureMatcher = None
    if FLOW_METHOD == "xfeat":
        if not (XFEAT_REPOSITORY_DIR / "hubconf.py").is_file() or not XFEAT_WEIGHTS_PATH.is_file():
            raise FileNotFoundError("Configure a local XFeat checkout and weights under Models/; see Docs/frame_overlap/README.md.")
        import torch

        # source='local' and pretrained=False prevent implicit model downloads.
        xFeatureMatcher = torch.hub.load(
            str(XFEAT_REPOSITORY_DIR), "XFeat", source="local", pretrained=False,
            top_k=ESTIMATOR_PARAMETERS["maxFeatureCount"],
        )
        xFeatureMatcher.net.load_state_dict(torch.load(
            str(XFEAT_WEIGHTS_PATH), map_location=xFeatureMatcher.dev, weights_only=True,
        ))
    cameraIntrinsics = None
    if CAMERA_INTRINSICS_PATH is not None:
        cameraIntrinsics = json.loads(Path(CAMERA_INTRINSICS_PATH).read_text(encoding="utf-8"))["full_resolution"]
    overlapEstimator = FrameAreaOverlapEstimator(
        flowMethod=FLOW_METHOD, xFeatureMatcher=xFeatureMatcher, **ESTIMATOR_PARAMETERS,
    )
    outputVideoPath = OUTPUT_DIR / f"{Path(INPUT_VIDEO_PATH).stem}_overlap_{TARGET_OVERLAP:g}.mp4"
    samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
        str(INPUT_VIDEO_PATH), str(outputVideoPath), overlapEstimator,
        targetOverlap=TARGET_OVERLAP, overlapTolerance=OVERLAP_TOLERANCE,
        targetFps=TARGET_FPS, outputWidth=OUTPUT_WIDTH, outputHeight=OUTPUT_HEIGHT,
        videoCodec=VIDEO_CODEC, cameraIntrinsics=cameraIntrinsics, overwriteOutputs=OVERWRITE_OUTPUTS, randomSeed=RANDOM_SEED,
    )
    print(json.dumps(samplingResult, indent=2))
    metadata = json.loads(Path(samplingResult["metadataFilePath"]).read_text(encoding="utf-8"))
    print(json.dumps(metadata["selectionSummary"], indent=2))
    for warningMessage in metadata["warnings"]:
        print(f"Warning: {warningMessage}")


if __name__ == "__main__":
    runFrameOverlapVideoSampling()
