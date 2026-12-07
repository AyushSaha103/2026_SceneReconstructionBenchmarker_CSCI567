"""Monocular YOLO depth inference, heatmap colorization, and RGB-D point-cloud projection."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import open3d as o3d
from ultralytics import YOLO


class YoloDepthPointCloudReconstructor:
    """Infer dense depth maps with YOLO and project RGB-D frames into Open3D point clouds."""

    @staticmethod
    def inferYoloDepthMapFromRgbFrame(
        rgbFrame: np.ndarray,
        depthModel: YOLO,
        inferenceImageSize: int = 512,
    ) -> np.ndarray:
        """Infer a dense float32 depth map (H, W) from an RGB frame using a loaded YOLO depth model."""
        if rgbFrame.ndim != 3 or rgbFrame.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB frame, got {rgbFrame.shape}")
        bgrFrame = cv2.cvtColor(rgbFrame, cv2.COLOR_RGB2BGR)
        depthResult = getattr(depthModel.predict(bgrFrame, imgsz=inferenceImageSize, verbose=False)[0], "depth", None)
        if depthResult is None:
            raise RuntimeError("YOLO output has no .depth attribute; check DEPTH_MODEL_PATH.")
        depthMap = depthResult.data.detach().cpu().numpy().astype(np.float32, copy=False)
        frameHeight, frameWidth = rgbFrame.shape[:2]
        return depthMap if depthMap.shape == (frameHeight, frameWidth) else cv2.resize(depthMap, (frameWidth, frameHeight), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def projectRgbdFrameToPointCloud(
        rgbFrame: np.ndarray,
        depthMap: np.ndarray,
        cameraIntrinsics: dict[str, Any],
        pixelSampleStride: int = 3,
    ) -> o3d.geometry.PointCloud:
        """Project an RGB frame, depth map, and loaded camera intrinsics into a colored Open3D PointCloud."""
        depthHeight, depthWidth = depthMap.shape[:2]
        if rgbFrame.shape[:2] != (depthHeight, depthWidth):
            rgbFrame = cv2.resize(rgbFrame, (depthWidth, depthHeight), interpolation=cv2.INTER_LINEAR)

        widthScale, heightScale = depthWidth / cameraIntrinsics["width"], depthHeight / cameraIntrinsics["height"]
        focalLengthX, focalLengthY = cameraIntrinsics["fx"] * widthScale, cameraIntrinsics["fy"] * heightScale
        principalPointX, principalPointY = cameraIntrinsics["cx"] * widthScale, cameraIntrinsics["cy"] * heightScale

        effectiveStride = max(1, int(pixelSampleStride))
        sampledDepthMeters = depthMap[::effectiveStride, ::effectiveStride].astype(np.float64)
        sampledRgbPixels = rgbFrame[::effectiveStride, ::effectiveStride]
        pixelColumnGrid, pixelRowGrid = np.meshgrid(
            np.arange(0, depthWidth, effectiveStride, dtype=np.float64),
            np.arange(0, depthHeight, effectiveStride, dtype=np.float64),
        )

        validDepthMask = np.isfinite(sampledDepthMeters) & (sampledDepthMeters > 0.0)
        validDepthValues = sampledDepthMeters[validDepthMask]
        pointCoordinates3d = np.stack(
            (
                (pixelColumnGrid[validDepthMask] - principalPointX) * validDepthValues / focalLengthX,
                (pixelRowGrid[validDepthMask] - principalPointY) * validDepthValues / focalLengthY,
                validDepthValues,
            ),
            axis=-1,
        )
        normalizedRgbColors = sampledRgbPixels[validDepthMask].astype(np.float64) / (255.0 if sampledRgbPixels.max(initial=0) > 1.0 else 1.0)

        pointCloud = o3d.geometry.PointCloud()
        pointCloud.points = o3d.utility.Vector3dVector(pointCoordinates3d)
        pointCloud.colors = o3d.utility.Vector3dVector(np.clip(normalizedRgbColors, 0.0, 1.0))
        return pointCloud

    @staticmethod
    def colorizeDepthMapToBgrHeatmap(depthMap: np.ndarray) -> np.ndarray:
        """Convert a float32 depth map into a BGR TURBO heatmap for display."""
        validDepthMask = np.isfinite(depthMap) & (depthMap > 0)
        if not np.any(validDepthMask):
            return np.zeros((*depthMap.shape[:2], 3), dtype=np.uint8)
        minDepthPercentile, maxDepthPercentile = np.percentile(depthMap[validDepthMask], [2.0, 98.0])
        normalizedDepth = np.clip((depthMap - minDepthPercentile) / max(float(maxDepthPercentile - minDepthPercentile), 1e-4), 0.0, 1.0)
        return cv2.applyColorMap(np.rint((1.0 - normalizedDepth) * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
