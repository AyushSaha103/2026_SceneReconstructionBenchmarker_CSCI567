"""VGGT batch inference, colored world-point clouds, and camera-to-world poses."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d
from PIL import Image
import torch
from torchvision.transforms import functional as visionTransforms


class VggtBatchSceneReconstructor:
    """Run a loaded VGGT model on one RGB batch and read its world points and camera poses.

    Axes are OpenCV: x right, y down, z forward. Depth, points, and pose translation
    share one arbitrary scene scale. describeVggtOutputDictionary prints each returned
    key with its shape and convention.
    """

    VGGT_PREPROCESS_IMAGE_SIZE = 518
    VGGT_PATCH_SIZE = 14

    @staticmethod
    def runVggtInferenceOnFrameBatch(rgbFrameBatch: list[np.ndarray], vggtModel: Any) -> dict[str, Any]:
        """Preprocess one RGB batch and run a single VGGT forward pass under torch.no_grad.

        vggtModel must already be loaded (call VGGT.from_pretrained once at startup)
        and is moved nowhere except that inputs are placed on its parameter device.
        The model is set to eval so the returned dictionary includes images.
        """
        if len(rgbFrameBatch) == 0:
            raise ValueError("rgbFrameBatch must contain at least one RGB frame")
        preprocessedFrameTensor = VggtBatchSceneReconstructor.preprocessRgbFrameBatchForVggt(rgbFrameBatch)
        return VggtBatchSceneReconstructor.runVggtForwardOnPreprocessedFrameTensor(preprocessedFrameTensor, vggtModel)

    @staticmethod
    def runVggtForwardOnPreprocessedFrameTensor(preprocessedFrameTensor: torch.Tensor, vggtModel: Any) -> dict[str, Any]:
        """Run one no-grad VGGT forward pass on an already preprocessed (S, 3, H, W) tensor.

        The tensor is moved onto the device and dtype of vggtModel. The model is set to
        eval so the returned dictionary includes images. vggtModel must already be loaded.
        """
        modelParameter = next(vggtModel.parameters())
        preprocessedFrameTensor = preprocessedFrameTensor.to(device=modelParameter.device, dtype=modelParameter.dtype)
        vggtModel.eval()
        with torch.no_grad():
            vggtOutputs = vggtModel(preprocessedFrameTensor)
        if not isinstance(vggtOutputs, dict):
            raise RuntimeError(f"VGGT forward pass returned {type(vggtOutputs).__name__}, expected a dict")
        return vggtOutputs

    @staticmethod
    def preprocessRgbFrameBatchForVggt(rgbFrameBatch: list[np.ndarray]) -> torch.Tensor:
        """Resize RGB uint8 frames to VGGT's crop preprocessing and return float tensor (S, 3, H, W) in [0, 1].

        Matches vggt.utils.load_fn.load_and_preprocess_images(..., mode='crop'): width is set to
        518, height keeps the aspect ratio and is rounded to a multiple of 14, then a center
        crop keeps height at most 518.
        """
        targetSize = VggtBatchSceneReconstructor.VGGT_PREPROCESS_IMAGE_SIZE
        patchSize = VggtBatchSceneReconstructor.VGGT_PATCH_SIZE
        preprocessedFrames = []
        for frameIndex, rgbFrame in enumerate(rgbFrameBatch):
            if rgbFrame.ndim != 3 or rgbFrame.shape[2] != 3:
                raise ValueError(f"Frame {frameIndex} must have shape (H, W, 3), got {rgbFrame.shape}")
            if rgbFrame.dtype != np.uint8:
                raise ValueError(f"Frame {frameIndex} must be RGB uint8, got {rgbFrame.dtype}")
            frameHeight, frameWidth = rgbFrame.shape[:2]
            if frameWidth <= 0 or frameHeight <= 0:
                raise ValueError(f"Frame {frameIndex} has an empty spatial size {(frameHeight, frameWidth)}")
            resizedWidth = targetSize
            resizedHeight = max(patchSize, round(frameHeight * (resizedWidth / frameWidth) / patchSize) * patchSize)
            rgbImage = Image.fromarray(rgbFrame, mode="RGB").resize((resizedWidth, resizedHeight), Image.Resampling.BICUBIC)
            frameTensor = visionTransforms.to_tensor(rgbImage)
            if frameTensor.shape[1] > targetSize:
                cropStartRow = (frameTensor.shape[1] - targetSize) // 2
                frameTensor = frameTensor[:, cropStartRow:cropStartRow + targetSize, :]
            preprocessedFrames.append(frameTensor)
        return torch.stack(preprocessedFrames, dim=0)

    @staticmethod
    def buildColoredPointCloudFromVggtOutputs(vggtOutputs: dict[str, Any]) -> o3d.geometry.PointCloud:
        """Stack VGGT world_points into one colored point cloud, dropping non-finite points.

        Colors come from the aligned images tensor. Open3D colors are RGB in [0, 1].
        Coordinates stay in VGGT's world frame and are not transformed by a camera pose.
        """
        worldPoints = VggtBatchSceneReconstructor._numpyFromVggtValue(vggtOutputs["world_points"])
        sourceImages = VggtBatchSceneReconstructor._numpyFromVggtValue(vggtOutputs["images"])
        worldPoints = VggtBatchSceneReconstructor._removeSceneBatchDimension(worldPoints, "world_points")
        sourceImages = VggtBatchSceneReconstructor._removeSceneBatchDimension(sourceImages, "images")
        if worldPoints.ndim != 4 or worldPoints.shape[-1] != 3:
            raise ValueError(f"world_points must have shape (S, H, W, 3) after removing the batch, got {worldPoints.shape}")
        if sourceImages.ndim != 4 or sourceImages.shape[1] != 3:
            raise ValueError(f"images must have shape (S, 3, H, W) after removing the batch, got {sourceImages.shape}")
        pointColors = np.transpose(sourceImages, (0, 2, 3, 1))
        if pointColors.shape[:3] != worldPoints.shape[:3]:
            raise ValueError(f"images spatial shape {pointColors.shape[:3]} does not match world_points {worldPoints.shape[:3]}")

        pointCoordinates = worldPoints.reshape(-1, 3).astype(np.float64, copy=False)
        flattenedColors = pointColors.reshape(-1, 3).astype(np.float64, copy=False)
        finitePointMask = np.isfinite(pointCoordinates).all(axis=1) & np.isfinite(flattenedColors).all(axis=1)
        finitePointCoordinates = pointCoordinates[finitePointMask]
        finitePointColors = np.clip(flattenedColors[finitePointMask], 0.0, 1.0)

        pointCloud = o3d.geometry.PointCloud()
        pointCloud.points = o3d.utility.Vector3dVector(finitePointCoordinates)
        pointCloud.colors = o3d.utility.Vector3dVector(finitePointColors)
        return pointCloud

    @staticmethod
    def extractCameraExtrinsicMatrices(vggtOutputs: dict[str, Any]) -> list[np.ndarray]:
        """Decode pose_enc into one 4x4 float64 camera-to-world matrix per frame.

        VGGT's pose_encoding_to_extri_intri returns OpenCV camera-from-world matrices
        [R|t] with shape (B, S, 3, 4). Each matrix here is the inverse, so it matches
        the camera-to-world convention used by PointCloudAndCameraTrajectoryViewer.
        """
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        poseEncoding = vggtOutputs["pose_enc"]
        if isinstance(poseEncoding, np.ndarray):
            poseEncoding = torch.from_numpy(poseEncoding)
        if poseEncoding.ndim == 2:
            poseEncoding = poseEncoding.unsqueeze(0)
        if poseEncoding.ndim != 3 or poseEncoding.shape[-1] != 9:
            raise ValueError(f"pose_enc must have shape (B, S, 9) or (S, 9), got {tuple(poseEncoding.shape)}")

        cameraFromWorldExtrinsics, _cameraIntrinsics = pose_encoding_to_extri_intri(
            poseEncoding,
            build_intrinsics=False,
        )
        if cameraFromWorldExtrinsics.shape[0] != 1:
            raise ValueError(f"Expected one scene in pose_enc, got batch size {cameraFromWorldExtrinsics.shape[0]}")
        cameraFromWorldExtrinsics = cameraFromWorldExtrinsics[0].detach().to(dtype=torch.float64, device="cpu").numpy()
        cameraToWorldMatrices: list[np.ndarray] = []
        for cameraFromWorldMatrix in cameraFromWorldExtrinsics:
            cameraFromWorldRotation = cameraFromWorldMatrix[:, :3]
            cameraFromWorldTranslation = cameraFromWorldMatrix[:, 3]
            cameraToWorldMatrix = np.eye(4, dtype=np.float64)
            cameraToWorldMatrix[:3, :3] = cameraFromWorldRotation.T
            cameraToWorldMatrix[:3, 3] = -cameraFromWorldRotation.T @ cameraFromWorldTranslation
            cameraToWorldMatrices.append(cameraToWorldMatrix)
        return cameraToWorldMatrices

    @staticmethod
    def describeVggtOutputDictionary(vggtOutputs: dict[str, Any]) -> str:
        """Summarize a live VGGT output dictionary with shape, dtype, and coordinate convention."""
        outputConventions = {
            "pose_enc": "camera-from-world absT_quaR_FoV: translation [0:3], quaternion XYZW [3:7], vertical and horizontal FoV radians [7:9]",
            "pose_enc_list": "per-iteration pose encodings; the last entry is pose_enc",
            "depth": "camera-frame Z depth, exp-activated and positive, same scene scale as world_points",
            "depth_conf": "exp(x)+1 confidence, greater than 1, larger is more confident",
            "world_points": "XYZ in the shared OpenCV world frame of pose_enc, already decoded from inv_log",
            "world_points_conf": "exp(x)+1 confidence, greater than 1, larger is more confident",
            "images": "preprocessed RGB in [0, 1], channel-first, aligned with depth and world_points; present in eval mode",
        }
        descriptionLines = []
        describedKeys = set()
        for outputKey in list(outputConventions) + [outputKey for outputKey in vggtOutputs if outputKey not in outputConventions]:
            if outputKey in describedKeys:
                continue
            describedKeys.add(outputKey)
            conventionText = outputConventions.get(outputKey, "returned by this forward pass")
            if outputKey not in vggtOutputs:
                descriptionLines.append(f"{outputKey}: missing. {conventionText}")
                continue
            descriptionLines.append(
                f"{outputKey}: {VggtBatchSceneReconstructor._formatValueShapeAndDtype(vggtOutputs[outputKey])}. {conventionText}"
            )
        return "\n".join(descriptionLines)

    @staticmethod
    def _removeSceneBatchDimension(outputArray: np.ndarray, outputKey: str) -> np.ndarray:
        if outputArray.ndim != 5:
            return outputArray
        if outputArray.shape[0] != 1:
            raise ValueError(f"{outputKey} has scene batch {outputArray.shape[0]}, expected 1")
        return outputArray[0]

    @staticmethod
    def _formatValueShapeAndDtype(outputValue: Any) -> str:
        if isinstance(outputValue, (torch.Tensor, np.ndarray)):
            return f"shape={tuple(outputValue.shape)}, dtype={outputValue.dtype}"
        if isinstance(outputValue, (list, tuple)):
            itemDescriptions = [VggtBatchSceneReconstructor._formatValueShapeAndDtype(item) for item in outputValue]
            return f"list[{len(outputValue)}] ({'; '.join(itemDescriptions)})"
        return f"type={type(outputValue).__name__}"

    @staticmethod
    def _numpyFromVggtValue(outputValue: Any) -> np.ndarray:
        if isinstance(outputValue, np.ndarray):
            return outputValue.astype(np.float32, copy=False)
        if isinstance(outputValue, torch.Tensor):
            return outputValue.detach().to(dtype=torch.float32, device="cpu").numpy()
        raise TypeError(f"Expected a torch.Tensor or numpy.ndarray, got {type(outputValue).__name__}")
