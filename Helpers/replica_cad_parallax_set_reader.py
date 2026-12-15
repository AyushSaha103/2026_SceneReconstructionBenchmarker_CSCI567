"""Read one ReplicaCAD parallax image set and write the evaluation files the VGGT evaluator reads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from PIL import Image


class ReplicaCadParallaxSetReader:
    """Read RGB frames, ground-truth cameras, and depth from one parallax set folder.

    A set folder such as Examples/V02/baseline_1000mm holds rgb/00.png..09.png,
    depth/00.npz..09.npz (float32 optical-axis Z in meters, 0 marks invalid pixels),
    cameras.npz (intrinsics, camera_to_world_cv, world_to_camera_cv), manifest.json,
    and ground_truth_merged.ply in Habitat world meters. Cameras are OpenCV:
    x right, y down, z forward. K uses pixel-center coordinates, so cx = (width - 1) / 2.
    """

    SHARED_REFERENCE_MASK_PIXEL_STRIDE = 4
    STARTING_VIEW_FRAME_INDEX = 0

    @staticmethod
    def readSetManifest(setDirectoryPath: str) -> dict[str, Any]:
        """Return the set's manifest.json, or raise if the folder is not a parallax set."""
        manifestPath = Path(setDirectoryPath) / "manifest.json"
        if not manifestPath.is_file():
            raise FileNotFoundError(f"Not a parallax set folder, no manifest.json in {setDirectoryPath}")
        return json.loads(manifestPath.read_text(encoding="utf-8"))

    @staticmethod
    def verifyParallaxSetFolder(setDirectoryPath: str) -> None:
        """Raise FileNotFoundError naming what is missing when setDirectoryPath is not a complete parallax set."""
        setDirectory = Path(setDirectoryPath)
        if not setDirectory.is_dir():
            raise FileNotFoundError(f"Parallax set folder does not exist: {setDirectoryPath}")
        for requiredFileName in ("manifest.json", "cameras.npz", "ground_truth_merged.ply"):
            if not (setDirectory / requiredFileName).is_file():
                raise FileNotFoundError(f"Parallax set folder {setDirectoryPath} has no {requiredFileName}")

    @staticmethod
    def readRgbFrames(setDirectoryPath: str, frameIndices: list[int]) -> list[np.ndarray]:
        """Return RGB uint8 frames of shape (H, W, 3) for frameIndices, in the order given."""
        frameRecords = ReplicaCadParallaxSetReader._frameRecordsForIndices(setDirectoryPath, frameIndices)
        return [
            np.asarray(Image.open(Path(setDirectoryPath) / frameRecord["rgb"]).convert("RGB"), dtype=np.uint8)
            for frameRecord in frameRecords
        ]

    @staticmethod
    def readGroundTruthDepthMaps(setDirectoryPath: str, frameIndices: list[int]) -> np.ndarray:
        """Return float32 depth maps (S, H, W) in meters for frameIndices; 0 marks invalid pixels."""
        frameRecords = ReplicaCadParallaxSetReader._frameRecordsForIndices(setDirectoryPath, frameIndices)
        return np.stack([np.load(Path(setDirectoryPath) / frameRecord["depth"])["depth"] for frameRecord in frameRecords], axis=0)

    @staticmethod
    def readGroundTruthCameras(setDirectoryPath: str, frameIndices: list[int]) -> dict[str, np.ndarray]:
        """Return the shared 3x3 intrinsic matrix and (S, 4, 4) camera-to-world poses for frameIndices."""
        ReplicaCadParallaxSetReader._frameRecordsForIndices(setDirectoryPath, frameIndices)
        groundTruthCameras = np.load(Path(setDirectoryPath) / "cameras.npz")
        return {
            "intrinsicMatrix": groundTruthCameras["intrinsics"].astype(np.float64),
            "cameraToWorldMatrices": groundTruthCameras["camera_to_world_cv"][[int(frameIndex) for frameIndex in frameIndices]].astype(np.float64),
        }

    @staticmethod
    def buildSceneId(setDirectoryPath: str) -> str:
        """Name a set by its view and baseline folders, for example V02_baseline_1000mm."""
        setDirectory = Path(setDirectoryPath).resolve()
        return f"{setDirectory.parent.name}_{setDirectory.name}"

    @staticmethod
    def readSharedRegionPixelMask(setDirectoryPath: str, frameIndices: list[int]) -> np.ndarray:
        """Return a (S, H, W) bool mask of pixels in the view's shared region for frameIndices.

        The shared region is what every frame of every baseline sees. Connor's
        shared_reference_mask.npz, next to the set folders, marks it every 4th pixel on the
        starting view, which is frame 0 of every set. Other frames get no shared pixels.
        Without that file the mask is all False.
        """
        ReplicaCadParallaxSetReader._frameRecordsForIndices(setDirectoryPath, frameIndices)
        setManifest = ReplicaCadParallaxSetReader.readSetManifest(setDirectoryPath)
        pixelMask = np.zeros((len(frameIndices), int(setManifest["height"]), int(setManifest["width"])), dtype=bool)
        sharedMaskPath = Path(setDirectoryPath).parent / "shared_reference_mask.npz"
        if not sharedMaskPath.is_file():
            return pixelMask
        sharedGrid = np.load(sharedMaskPath)["mask"].astype(bool)
        pixelStride = ReplicaCadParallaxSetReader.SHARED_REFERENCE_MASK_PIXEL_STRIDE
        expectedGridShape = pixelMask[0, ::pixelStride, ::pixelStride].shape
        if sharedGrid.shape != expectedGridShape:
            raise ValueError(f"{sharedMaskPath} has grid {sharedGrid.shape}; every {pixelStride}th pixel of the set gives {expectedGridShape}")
        for framePosition, frameIndex in enumerate(frameIndices):
            if int(frameIndex) == ReplicaCadParallaxSetReader.STARTING_VIEW_FRAME_INDEX:
                pixelMask[framePosition, ::pixelStride, ::pixelStride] = sharedGrid
        return pixelMask

    @staticmethod
    def writeEvaluationManifest(setDirectoryPath: str, outputDirectoryPath: str, frameIndices: list[int]) -> str:
        """Write the evaluation files for one batch of frameIndices into outputDirectoryPath and return the manifest path.

        These are the files VggtReconstructionEvaluator reads. VGGT puts its world frame at the
        batch's first camera, so ground truth is moved into the OpenCV camera frame of
        frameIndices[0] (still meters). In Habitat's world frame the evaluator's ICP starts too
        far from the true rotation and stalls. Files: camera_intrinsics.json,
        reference_cloud_in_first_camera_frame.ply (ground_truth_merged.ply moved),
        ground_truth_frames_in_first_camera_frame.npz (per-frame depth, cameras, K and the
        shared-region pixel mask, for pixel-matched scoring), and evaluation_manifest.json.
        Nothing is written into the set folder.
        """
        frameIndices = [int(frameIndex) for frameIndex in frameIndices]
        if len(frameIndices) == 0:
            raise ValueError("frameIndices must name at least one frame")
        setDirectory = Path(setDirectoryPath).resolve()
        outputDirectory = Path(outputDirectoryPath)
        if outputDirectory.resolve() == setDirectory or setDirectory in outputDirectory.resolve().parents:
            raise ValueError(f"Output folder {outputDirectoryPath} is inside the parallax set folder; write evaluation files elsewhere")
        setManifest = ReplicaCadParallaxSetReader.readSetManifest(setDirectoryPath)
        groundTruthPointCloudPath = setDirectory / "ground_truth_merged.ply"
        if not groundTruthPointCloudPath.is_file():
            raise FileNotFoundError(f"Missing ground-truth cloud {groundTruthPointCloudPath}")
        groundTruthCameras = ReplicaCadParallaxSetReader.readGroundTruthCameras(setDirectoryPath, frameIndices)
        firstCameraFromWorldMatrix = np.linalg.inv(groundTruthCameras["cameraToWorldMatrices"][0])
        intrinsicMatrix = np.asarray(setManifest["intrinsics"], dtype=np.float64)
        outputDirectory.mkdir(parents=True, exist_ok=True)
        referencePointCloud = o3d.io.read_point_cloud(str(groundTruthPointCloudPath))
        referencePointCloud.transform(firstCameraFromWorldMatrix)
        referencePointCloudPath = (outputDirectory / "reference_cloud_in_first_camera_frame.ply").resolve()
        if not o3d.io.write_point_cloud(str(referencePointCloudPath), referencePointCloud):
            raise RuntimeError(f"Open3D could not write {referencePointCloudPath}")
        groundTruthFramesFileName = "ground_truth_frames_in_first_camera_frame.npz"
        np.savez_compressed(
            outputDirectory / groundTruthFramesFileName,
            frameIndices=np.asarray(frameIndices, dtype=np.int64),
            depthMaps=ReplicaCadParallaxSetReader.readGroundTruthDepthMaps(setDirectoryPath, frameIndices),
            cameraToWorldMatrices=firstCameraFromWorldMatrix @ groundTruthCameras["cameraToWorldMatrices"],
            intrinsicMatrix=groundTruthCameras["intrinsicMatrix"],
            sharedRegionPixelMask=ReplicaCadParallaxSetReader.readSharedRegionPixelMask(setDirectoryPath, frameIndices),
        )
        cameraIntrinsicsPayload = {
            "full_resolution": {
                "width": int(setManifest["width"]),
                "height": int(setManifest["height"]),
                "fx": float(intrinsicMatrix[0, 0]),
                "fy": float(intrinsicMatrix[1, 1]),
                "cx": float(intrinsicMatrix[0, 2]),
                "cy": float(intrinsicMatrix[1, 2]),
                "K": intrinsicMatrix.tolist(),
            }
        }
        (outputDirectory / "camera_intrinsics.json").write_text(json.dumps(cameraIntrinsicsPayload, indent=2), encoding="utf-8")
        evaluationManifest = {
            "sceneId": ReplicaCadParallaxSetReader.buildSceneId(setDirectoryPath),
            "cameraIntrinsicsFilePath": "camera_intrinsics.json",
            "referencePointCloudFilePath": str(referencePointCloudPath),
            "referenceFrameIndex": frameIndices[0],
            "groundTruthFramesFilePath": groundTruthFramesFileName,
            "groundTruthPointCloudFilePath": str(groundTruthPointCloudPath),
            "seriesId": setManifest.get("viewId"),
            "viewId": setManifest.get("viewId"),
            "scene": setManifest.get("scene"),
            "baselineMeters": setManifest.get("baselineMeters"),
        }
        manifestPath = outputDirectory / "evaluation_manifest.json"
        manifestPath.write_text(json.dumps(evaluationManifest, indent=2), encoding="utf-8")
        return str(manifestPath)

    @staticmethod
    def _frameRecordsForIndices(setDirectoryPath: str, frameIndices: list[int]) -> list[dict[str, Any]]:
        frameRecordsByIndex = {
            int(frameRecord["index"]): frameRecord
            for frameRecord in ReplicaCadParallaxSetReader.readSetManifest(setDirectoryPath)["frames"]
        }
        for frameIndex in frameIndices:
            if int(frameIndex) not in frameRecordsByIndex:
                raise IndexError(f"Frame {frameIndex} is not in {setDirectoryPath}; it has frames {sorted(frameRecordsByIndex)}")
        return [frameRecordsByIndex[int(frameIndex)] for frameIndex in frameIndices]
