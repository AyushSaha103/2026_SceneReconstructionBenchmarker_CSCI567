"""Write a tiny synthetic parallax set and provide a fake VGGT model with a known answer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image
from vggt.utils.pose_enc import extri_intri_to_pose_encoding

SYNTHETIC_DEPTH_METERS = 2.0
SYNTHETIC_CAMERA_STEP_METERS = 0.1
SYNTHETIC_FOCAL_LENGTH_PIXELS = 40.0
SHARED_REFERENCE_MASK_PIXEL_STRIDE = 4
# Connor's sets are already VGGT's input size, so VGGT pixels line up 1:1 with ground-truth pixels.
VGGT_NATIVE_WIDTH, VGGT_NATIVE_HEIGHT = 518, 392
FAKE_VGGT_HORIZONTAL_FIELD_OF_VIEW_RADIANS = 1.2
FAKE_VGGT_FOCAL_LENGTH_PIXELS = (VGGT_NATIVE_WIDTH / 2) / np.tan(FAKE_VGGT_HORIZONTAL_FIELD_OF_VIEW_RADIANS / 2)


def writeSyntheticParallaxSet(
    setDirectory: Path,
    frameCount: int = 4,
    imageWidth: int = 56,
    imageHeight: int = 42,
    cameraStepMeters: float = SYNTHETIC_CAMERA_STEP_METERS,
    focalLengthPixels: float = SYNTHETIC_FOCAL_LENGTH_PIXELS,
    randomSeed: int = 0,
) -> None:
    """Write rgb/, depth/, cameras.npz, manifest.json and ground_truth_merged.ply in Connor's layout.

    Camera i sits at x = cameraStepMeters * i looking down +Z, and every pixel sees a wall 2 m away.
    The view folder also gets a shared_reference_mask.npz whose top-left quarter is shared.
    """
    intrinsicMatrix = np.array([
        [focalLengthPixels, 0.0, (imageWidth - 1) / 2],
        [0.0, focalLengthPixels, (imageHeight - 1) / 2],
        [0.0, 0.0, 1.0],
    ])
    cameraToWorldMatrices = np.tile(np.eye(4), (frameCount, 1, 1))
    cameraToWorldMatrices[:, 0, 3] = cameraStepMeters * np.arange(frameCount)
    (setDirectory / "rgb").mkdir(parents=True)
    (setDirectory / "depth").mkdir()
    randomGenerator = np.random.default_rng(randomSeed)
    frameRecords = []
    for frameIndex in range(frameCount):
        rgbFrame = randomGenerator.integers(0, 256, (imageHeight, imageWidth, 3), dtype=np.uint8)
        Image.fromarray(rgbFrame).save(setDirectory / "rgb" / f"{frameIndex:02d}.png")
        depthMap = np.full((imageHeight, imageWidth), SYNTHETIC_DEPTH_METERS, dtype=np.float32)
        np.savez_compressed(setDirectory / "depth" / f"{frameIndex:02d}.npz", depth=depthMap)
        frameRecords.append({"index": frameIndex, "rgb": f"rgb/{frameIndex:02d}.png", "depth": f"depth/{frameIndex:02d}.npz"})
    np.savez_compressed(
        setDirectory / "cameras.npz",
        intrinsics=intrinsicMatrix,
        camera_to_world_cv=cameraToWorldMatrices,
        world_to_camera_cv=np.linalg.inv(cameraToWorldMatrices),
    )
    setManifest = {
        "viewId": setDirectory.parent.name,
        "scene": "Synthetic_wall",
        "imageCount": frameCount,
        "baselineMeters": cameraStepMeters * (frameCount - 1),
        "width": imageWidth,
        "height": imageHeight,
        "intrinsics": intrinsicMatrix.tolist(),
        "frames": frameRecords,
    }
    (setDirectory / "manifest.json").write_text(json.dumps(setManifest, indent=2), encoding="utf-8")
    wallX, wallY = np.meshgrid(np.linspace(-1.4, 1.7, 62), np.linspace(-1.05, 1.05, 42))
    wallPoints = np.column_stack([wallX.ravel(), wallY.ravel(), np.full(wallX.size, SYNTHETIC_DEPTH_METERS)])
    o3d.io.write_point_cloud(str(setDirectory / "ground_truth_merged.ply"), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(wallPoints)))
    sharedMaskPath = setDirectory.parent / "shared_reference_mask.npz"
    if not sharedMaskPath.exists():
        gridRowCount = -(-imageHeight // SHARED_REFERENCE_MASK_PIXEL_STRIDE)
        gridColumnCount = -(-imageWidth // SHARED_REFERENCE_MASK_PIXEL_STRIDE)
        sharedGrid = np.zeros((gridRowCount, gridColumnCount), dtype=bool)
        sharedGrid[: gridRowCount // 2, : gridColumnCount // 2] = True
        np.savez_compressed(sharedMaskPath, mask=sharedGrid)


class FakeVggtModel(torch.nn.Module):
    """Return VGGT-shaped outputs for a known scene: batch camera i at x = 0.1 * i, every pixel 2 m deep.

    sceneScale multiplies every length, like VGGT's own arbitrary units. outlierFraction of the
    image rows, from the top, are predicted three times too far away.
    """

    HORIZONTAL_FIELD_OF_VIEW_RADIANS = FAKE_VGGT_HORIZONTAL_FIELD_OF_VIEW_RADIANS
    OUTLIER_DEPTH_FACTOR = 3.0

    def __init__(self, sceneScale: float = 1.0, outlierFraction: float = 0.0) -> None:
        super().__init__()
        self.deviceAnchor = torch.nn.Parameter(torch.zeros(1))
        self.sceneScale = sceneScale
        self.outlierFraction = outlierFraction

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        frameCount, _, imageHeight, imageWidth = images.shape
        focalLength = float((imageWidth / 2) / np.tan(self.HORIZONTAL_FIELD_OF_VIEW_RADIANS / 2))
        intrinsics = torch.tensor(
            [[focalLength, 0.0, imageWidth / 2], [0.0, focalLength, imageHeight / 2], [0.0, 0.0, 1.0]]
        ).expand(1, frameCount, 3, 3)
        cameraCenterX = SYNTHETIC_CAMERA_STEP_METERS * torch.arange(frameCount, dtype=torch.float32)
        worldToCamera = torch.zeros(1, frameCount, 3, 4)
        worldToCamera[..., :3, :3] = torch.eye(3)
        worldToCamera[0, :, 0, 3] = -cameraCenterX * self.sceneScale
        poseEncoding = extri_intri_to_pose_encoding(worldToCamera, intrinsics, image_size_hw=(imageHeight, imageWidth))
        pixelColumns, pixelRows = torch.meshgrid(
            torch.arange(imageWidth, dtype=torch.float32), torch.arange(imageHeight, dtype=torch.float32), indexing="xy"
        )
        cameraX = (pixelColumns - imageWidth / 2) * SYNTHETIC_DEPTH_METERS / focalLength
        cameraY = (pixelRows - imageHeight / 2) * SYNTHETIC_DEPTH_METERS / focalLength
        worldPoints = torch.stack([
            cameraX.expand(frameCount, -1, -1) + cameraCenterX[:, None, None],
            cameraY.expand(frameCount, -1, -1),
            torch.full((frameCount, imageHeight, imageWidth), SYNTHETIC_DEPTH_METERS),
        ], dim=-1)[None] * self.sceneScale
        depth = torch.full((1, frameCount, imageHeight, imageWidth, 1), SYNTHETIC_DEPTH_METERS * self.sceneScale)
        outlierRowCount = int(round(imageHeight * self.outlierFraction))
        if outlierRowCount > 0:
            depth[:, :, :outlierRowCount] *= self.OUTLIER_DEPTH_FACTOR
            cameraCenters = torch.zeros(frameCount, 1, 1, 3)
            cameraCenters[:, 0, 0, 0] = cameraCenterX * self.sceneScale
            worldPoints[0, :, :outlierRowCount] = cameraCenters + self.OUTLIER_DEPTH_FACTOR * (
                worldPoints[0, :, :outlierRowCount] - cameraCenters
            )
        confidence = torch.full((1, frameCount, imageHeight, imageWidth), 2.0)
        return {
            "pose_enc": poseEncoding,
            "depth": depth,
            "depth_conf": confidence,
            "world_points": worldPoints,
            "world_points_conf": confidence.clone(),
            "images": images[None],
        }
