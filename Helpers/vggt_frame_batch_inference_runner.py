"""Run VGGT on frame-index batches from a parallax set and package the predictions for evaluation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import torch
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from Helpers.replica_cad_parallax_set_reader import ReplicaCadParallaxSetReader
from Helpers.vggt_batch_scene_reconstructor import VggtBatchSceneReconstructor


class VggtFrameBatchInferenceRunner:
    """VGGT_inference_func from the 12/06 architecture diagram.

    Each batch of at most MAX_VGGT_BATCH_SIZE frames is one VGGT forward pass and stays in
    its own VGGT world frame: the batch's first camera, at VGGT's arbitrary scale. Batches
    are not stitched together, because every planned input is a single ten-frame set.

    Each returned dict keeps the keys VggtReconstructionEvaluator reads (vggtOutputs and the
    three timings) and adds decoded numpy geometry, for S frames of H x W preprocessed pixels:

    - frameIndices: the batch's frame indices, in input order
    - cameraIntrinsicMatrices: (S, 3, 3) predicted K, principal point at the image center
    - cameraToWorldMatrices: (S, 4, 4) OpenCV camera-to-world poses
    - depthMaps, depthConfidenceMaps: (S, H, W)
    - depthUnprojectedWorldPoints: (S, H, W, 3) from predicted depth and cameras
    - pointMapWorldPoints, pointMapConfidenceMaps: (S, H, W, 3) and (S, H, W) from the point head
    """

    MAX_VGGT_BATCH_SIZE = 10
    SAVED_FLOAT_OUTPUT_KEYS = ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf")

    @staticmethod
    def loadVggtModel(checkpointFilePath: str | None, vggtModelId: str, device: torch.device) -> VGGT:
        """Load VGGT-1B from checkpointFilePath when that file exists, otherwise from Hugging Face, in eval mode."""
        if checkpointFilePath is not None and Path(checkpointFilePath).is_file():
            vggtModel = VGGT()
            vggtModel.load_state_dict(torch.load(checkpointFilePath, map_location="cpu", mmap=True, weights_only=True))
        else:
            vggtModel = VGGT.from_pretrained(vggtModelId)
        return vggtModel.to(device).eval()

    @staticmethod
    def runVggtInferenceOnFrameBatches(
        frameIndexBatches: list[list[int]], formattedDatasetFilePath: str, vggtModel: Any
    ) -> list[dict[str, Any]]:
        """Run one VGGT forward pass per batch of frame indices from the parallax set folder formattedDatasetFilePath."""
        VggtFrameBatchInferenceRunner._validateFrameIndexBatches(frameIndexBatches)
        modelDevice = next(vggtModel.parameters()).device
        predictionBatches = []
        for frameIndices in frameIndexBatches:
            rgbFrames = ReplicaCadParallaxSetReader.readRgbFrames(formattedDatasetFilePath, frameIndices)
            preprocessStartedAt = time.perf_counter()
            preprocessedFrameTensor = VggtBatchSceneReconstructor.preprocessRgbFrameBatchForVggt(rgbFrames)
            forwardStartedAt = time.perf_counter()
            vggtOutputs = VggtBatchSceneReconstructor.runVggtForwardOnPreprocessedFrameTensor(preprocessedFrameTensor, vggtModel)
            if modelDevice.type == "cuda":
                torch.cuda.synchronize(modelDevice)
            postprocessStartedAt = time.perf_counter()
            predictionGeometry = VggtFrameBatchInferenceRunner.decodeVggtPredictionGeometry(vggtOutputs)
            postprocessFinishedAt = time.perf_counter()
            predictionBatches.append({
                "frameIndices": [int(frameIndex) for frameIndex in frameIndices],
                "vggtOutputs": vggtOutputs,
                "preprocessSeconds": forwardStartedAt - preprocessStartedAt,
                "forwardSeconds": postprocessStartedAt - forwardStartedAt,
                "postprocessSeconds": postprocessFinishedAt - postprocessStartedAt,
                **predictionGeometry,
            })
        return predictionBatches

    @staticmethod
    def decodeVggtPredictionGeometry(vggtOutputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Decode cameras, depth, and both kinds of world points from one batch's VGGT outputs."""
        imageHeight, imageWidth = VggtBatchSceneReconstructor.readPreprocessedImageSizeFromVggtOutputs(vggtOutputs)
        worldToCameraMatrices, cameraIntrinsicMatrices = pose_encoding_to_extri_intri(
            vggtOutputs["pose_enc"], image_size_hw=(imageHeight, imageWidth), build_intrinsics=True
        )
        worldToCameraMatrices = VggtFrameBatchInferenceRunner._numpyFromFirstScene(worldToCameraMatrices)
        cameraIntrinsicMatrices = VggtFrameBatchInferenceRunner._numpyFromFirstScene(cameraIntrinsicMatrices)
        depthMaps = VggtFrameBatchInferenceRunner._numpyFromFirstScene(vggtOutputs["depth"])[..., 0]
        # VGGT's helper squeezes a trailing axis with NumPy, so it needs depth as (S, H, W, 1).
        depthUnprojectedWorldPoints = unproject_depth_map_to_point_map(depthMaps[..., None], worldToCameraMatrices, cameraIntrinsicMatrices)
        return {
            "cameraIntrinsicMatrices": cameraIntrinsicMatrices.astype(np.float64),
            "cameraToWorldMatrices": np.stack(VggtBatchSceneReconstructor.extractCameraExtrinsicMatrices(vggtOutputs), axis=0),
            "depthMaps": depthMaps,
            "depthConfidenceMaps": VggtFrameBatchInferenceRunner._numpyFromFirstScene(vggtOutputs["depth_conf"]),
            "depthUnprojectedWorldPoints": depthUnprojectedWorldPoints.astype(np.float32),
            "pointMapWorldPoints": VggtFrameBatchInferenceRunner._numpyFromFirstScene(vggtOutputs["world_points"]),
            "pointMapConfidenceMaps": VggtFrameBatchInferenceRunner._numpyFromFirstScene(vggtOutputs["world_points_conf"]),
        }

    @staticmethod
    def writeDepthUnprojectedPointCloudToPly(predictionBatch: dict[str, Any], plyFilePath: str, confidenceKeepPercentile: float) -> int:
        """Save the batch's depth-and-camera points at or above a depth-confidence percentile as a colored PLY.

        Colors come from the preprocessed input images. Returns the number of points written.
        """
        worldPoints = predictionBatch["depthUnprojectedWorldPoints"].reshape(-1, 3)
        confidenceValues = predictionBatch["depthConfidenceMaps"].reshape(-1)
        pointColors = np.transpose(
            VggtFrameBatchInferenceRunner._numpyFromFirstScene(predictionBatch["vggtOutputs"]["images"]), (0, 2, 3, 1)
        ).reshape(-1, 3)
        finitePointMask = np.isfinite(worldPoints).all(axis=1) & np.isfinite(confidenceValues)
        if not finitePointMask.any():
            raise ValueError(f"Batch with frames {predictionBatch['frameIndices']} has no finite depth points to save")
        confidenceThreshold = np.percentile(confidenceValues[finitePointMask], confidenceKeepPercentile)
        keptPointMask = finitePointMask & (confidenceValues >= confidenceThreshold)
        pointCloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(worldPoints[keptPointMask].astype(np.float64)))
        pointCloud.colors = o3d.utility.Vector3dVector(np.clip(pointColors[keptPointMask], 0.0, 1.0).astype(np.float64))
        Path(plyFilePath).parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_point_cloud(plyFilePath, pointCloud):
            raise RuntimeError(f"Open3D could not write {plyFilePath}")
        return int(keptPointMask.sum())

    @staticmethod
    def saveVggtPredictionBatch(predictionBatch: dict[str, Any], npzFilePath: str) -> None:
        """Save one batch's raw VGGT outputs, frame indices, and timings, so evaluation can run later without VGGT.

        Float outputs stay float32. The preprocessed images are stored as uint8, since they only color plots.
        """
        vggtOutputs = predictionBatch["vggtOutputs"]
        savedArrays = {
            outputKey: vggtOutputs[outputKey].detach().to(dtype=torch.float32, device="cpu").numpy()
            for outputKey in VggtFrameBatchInferenceRunner.SAVED_FLOAT_OUTPUT_KEYS
        }
        imageValues = vggtOutputs["images"].detach().to(dtype=torch.float32, device="cpu").numpy()
        savedArrays["images"] = np.clip(np.round(imageValues * 255.0), 0, 255).astype(np.uint8)
        Path(npzFilePath).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npzFilePath,
            frameIndices=np.asarray(predictionBatch["frameIndices"], dtype=np.int64),
            preprocessSeconds=float(predictionBatch["preprocessSeconds"]),
            forwardSeconds=float(predictionBatch["forwardSeconds"]),
            postprocessSeconds=float(predictionBatch["postprocessSeconds"]),
            **savedArrays,
        )

    @staticmethod
    def loadVggtPredictionBatch(npzFilePath: str) -> dict[str, Any]:
        """Rebuild a batch saved by saveVggtPredictionBatch in the same form runVggtInferenceOnFrameBatches returns."""
        with np.load(npzFilePath) as savedArrays:
            vggtOutputs = {
                outputKey: torch.from_numpy(savedArrays[outputKey].astype(np.float32))
                for outputKey in VggtFrameBatchInferenceRunner.SAVED_FLOAT_OUTPUT_KEYS
            }
            vggtOutputs["images"] = torch.from_numpy(savedArrays["images"].astype(np.float32) / 255.0)
            predictionBatch = {
                "frameIndices": [int(frameIndex) for frameIndex in savedArrays["frameIndices"]],
                "vggtOutputs": vggtOutputs,
                "preprocessSeconds": float(savedArrays["preprocessSeconds"]),
                "forwardSeconds": float(savedArrays["forwardSeconds"]),
                "postprocessSeconds": float(savedArrays["postprocessSeconds"]),
            }
        predictionBatch.update(VggtFrameBatchInferenceRunner.decodeVggtPredictionGeometry(vggtOutputs))
        return predictionBatch

    @staticmethod
    def verifyPredictionBatchMatchesSetFrames(predictionBatch: dict[str, Any], formattedDatasetFilePath: str) -> None:
        """Raise ValueError unless the batch was predicted from this set's frames.

        Every set uses frames 0-9, so frame indices cannot tell sets apart. The saved input images
        can: a prediction file in the wrong set folder would otherwise be scored against the wrong
        ground truth. Saved images are rounded to uint8, hence the 1/255 tolerance.
        """
        expectedImages = VggtBatchSceneReconstructor.preprocessRgbFrameBatchForVggt(
            ReplicaCadParallaxSetReader.readRgbFrames(formattedDatasetFilePath, predictionBatch["frameIndices"])
        ).numpy()
        savedImages = VggtFrameBatchInferenceRunner._numpyFromFirstScene(predictionBatch["vggtOutputs"]["images"])
        if savedImages.shape != expectedImages.shape or float(np.max(np.abs(savedImages - expectedImages))) > 1.0 / 255.0:
            raise ValueError(
                f"Predictions for frames {predictionBatch['frameIndices']} were not made from the images in {formattedDatasetFilePath}"
            )

    @staticmethod
    def _validateFrameIndexBatches(frameIndexBatches: list[list[int]]) -> None:
        if len(frameIndexBatches) == 0:
            raise ValueError("frameIndexBatches must contain at least one batch")
        for batchIndex, frameIndices in enumerate(frameIndexBatches):
            if len(frameIndices) == 0:
                raise ValueError(f"Batch {batchIndex} has no frame indices")
            if len(frameIndices) > VggtFrameBatchInferenceRunner.MAX_VGGT_BATCH_SIZE:
                raise ValueError(
                    f"Batch {batchIndex} has {len(frameIndices)} frames; VGGT batches hold at most "
                    f"{VggtFrameBatchInferenceRunner.MAX_VGGT_BATCH_SIZE}"
                )
            if len(set(frameIndices)) != len(frameIndices):
                raise ValueError(f"Batch {batchIndex} repeats a frame index: {list(frameIndices)}")

    @staticmethod
    def _numpyFromFirstScene(outputTensor: torch.Tensor) -> np.ndarray:
        """Drop VGGT's leading scene axis (always 1 here) and return float32 numpy on the CPU."""
        return outputTensor[0].detach().to(dtype=torch.float32, device="cpu").numpy()
