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

    VGGT's forward pass (eval mode, no query points) returns these keys. Shapes use
    B = 1 scene batch, S = frames in the batch, and H, W = the preprocessed image size
    (width 518, height a multiple of 14). Axes are OpenCV: x right, y down, z forward.
    Depth, points, and pose translation share one scene scale; that scale is not a
    calibrated meter unit.

    - pose_enc: float tensor [B, S, 9], last camera-head iteration. Layout
      absT_quaR_FoV: [0:3] camera-from-world translation, [3:7] quaternion XYZW
      (scalar last), [7] vertical FoV in radians, [8] horizontal FoV in radians.
    - pose_enc_list: list of [B, S, 9] tensors, one per camera-head iteration.
      pose_enc is the last entry.
    - depth: float tensor [B, S, H, W, 1]. Per-pixel Z depth in each camera frame,
      already exp-activated so every value is positive.
    - depth_conf: float tensor [B, S, H, W]. Per-pixel depth confidence, already
      exp(x)+1 activated, so values are greater than 1. Larger means more confident.
    - world_points: float tensor [B, S, H, W, 3]. XYZ of each pixel in one shared
      world frame (the same frame as pose_enc), already decoded from the inv_log head.
    - world_points_conf: float tensor [B, S, H, W]. World-point confidence with the
      same exp(x)+1 range as depth_conf.
    - images: float tensor [B, S, 3, H, W] in [0, 1], RGB, stored only while the
      model is in eval mode. These are the preprocessed inputs, aligned with depth
      and world_points.

    Intrinsics are not a forward-pass key. They are recovered from the two FoV
    values with the principal point at the preprocessed image center, (W / 2, H / 2).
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
    def convertRgbFrameBatchToPointCloud(rgbFrameBatch: list[np.ndarray], vggtModel: Any) -> o3d.geometry.PointCloud:
        """Run VGGT on rgbFrameBatch and return a colored world-frame Open3D point cloud."""
        vggtOutputs = VggtBatchSceneReconstructor.runVggtInferenceOnFrameBatch(rgbFrameBatch, vggtModel)
        return VggtBatchSceneReconstructor.buildColoredPointCloudFromVggtOutputs(vggtOutputs)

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
        finitePointColors = flattenedColors[finitePointMask]
        if finitePointColors.size > 0 and finitePointColors.max() > 1.0:
            finitePointColors = finitePointColors / 255.0

        pointCloud = o3d.geometry.PointCloud()
        pointCloud.points = o3d.utility.Vector3dVector(finitePointCoordinates)
        pointCloud.colors = o3d.utility.Vector3dVector(np.clip(finitePointColors, 0.0, 1.0))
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

        imageHeight, imageWidth = VggtBatchSceneReconstructor.readPreprocessedImageSizeFromVggtOutputs(vggtOutputs)
        cameraFromWorldExtrinsics, _cameraIntrinsics = pose_encoding_to_extri_intri(
            poseEncoding,
            image_size_hw=(imageHeight, imageWidth),
            build_intrinsics=True,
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
    def readPreprocessedImageSizeFromVggtOutputs(vggtOutputs: dict[str, Any]) -> tuple[int, int]:
        """Return (height, width) of the tensors VGGT actually ran on."""
        if "images" in vggtOutputs:
            imageShape = tuple(vggtOutputs["images"].shape)
            if len(imageShape) == 5:
                return int(imageShape[-2]), int(imageShape[-1])
            if len(imageShape) == 4:
                return int(imageShape[-2]), int(imageShape[-1])
        if "world_points" in vggtOutputs:
            worldPointShape = tuple(vggtOutputs["world_points"].shape)
            if len(worldPointShape) == 5:
                return int(worldPointShape[2]), int(worldPointShape[3])
            if len(worldPointShape) == 4:
                return int(worldPointShape[1]), int(worldPointShape[2])
        raise ValueError("VGGT outputs do not include images or world_points, so the preprocessed size is unknown")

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
