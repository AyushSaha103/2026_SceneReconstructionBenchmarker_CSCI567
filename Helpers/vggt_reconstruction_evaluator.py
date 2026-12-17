"""Score VGGT batches against a reference batch and write the Chamfer table.

Distances are in the reference cloud's arbitrary scene scale after a similarity
alignment (rotation, translation, and one uniform scale). They are not meters.
When no separate reference cloud is available, referenceBatchIndex is the
reference reconstruction. Its Chamfer is an identity check. Other batches are
aligned onto its confidence-filtered points.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch


class VggtReconstructionEvaluator:
    """Align VGGT world points to a reference batch and write symmetric Chamfer distances."""

    CONFIDENCE_KEEP_PERCENTILE = 50.0
    ALIGNMENT_POINT_COUNT = 6000
    METRIC_POINT_COUNT = 15000
    ICP_ITERATION_COUNT = 12
    ICP_INLIER_PERCENTILE = 80.0
    RANDOM_SEED = 0

    CSV_FIELD_NAMES = (
        "sceneId",
        "batchIndex",
        "frameIndices",
        "isReferenceIdentity",
        "referenceBatchIndex",
        "finitePointCount",
        "keptPointCount",
        "keptPointFraction",
        "alignmentScale",
        "accuracyDistance",
        "completenessDistance",
        "symmetricChamferDistance",
    )

    @staticmethod
    def evaluateVggtPredictionBatches(
        frameIndexBatches: list[list[int]],
        formattedDatasetFilePath: str,
        vggtPredictionBatches: list[dict[str, Any]],
        outputDirectoryPath: str,
        referenceBatchIndex: int = 0,
    ) -> dict[str, Any]:
        """Score each prediction batch against referenceBatchIndex and write metrics.csv."""
        if len(frameIndexBatches) == 0:
            raise ValueError("frameIndexBatches must contain at least one batch")
        if len(frameIndexBatches) != len(vggtPredictionBatches):
            raise ValueError(
                f"frameIndexBatches has {len(frameIndexBatches)} batches and "
                f"vggtPredictionBatches has {len(vggtPredictionBatches)}"
            )
        if referenceBatchIndex < 0 or referenceBatchIndex >= len(vggtPredictionBatches):
            raise ValueError(
                f"referenceBatchIndex must be inside 0..{len(vggtPredictionBatches) - 1}, "
                f"got {referenceBatchIndex}"
            )
        datasetPath = Path(formattedDatasetFilePath)
        if not datasetPath.exists():
            raise FileNotFoundError(
                f"Formatted dataset path does not exist: {datasetPath}"
            )
        sceneId = datasetPath.name if datasetPath.is_dir() else datasetPath.parent.name
        normalizedFrameIndexBatches = [
            VggtReconstructionEvaluator._normalizeFrameIndices(frameIndices, batchIndex)
            for batchIndex, frameIndices in enumerate(frameIndexBatches)
        ]
        parsedBatches = []
        for batchIndex, (frameIndices, predictionBatch) in enumerate(
            zip(normalizedFrameIndexBatches, vggtPredictionBatches)
        ):
            if (
                not isinstance(predictionBatch, dict)
                or "vggtOutputs" not in predictionBatch
            ):
                raise ValueError(
                    f"Prediction batch {batchIndex} must be a dict with vggtOutputs"
                )
            parsedBatch = VggtReconstructionEvaluator._parseVggtPrediction(
                predictionBatch["vggtOutputs"], batchIndex
            )
            if parsedBatch["frameCount"] != len(frameIndices):
                raise ValueError(
                    f"Batch {batchIndex} has {parsedBatch['frameCount']} VGGT frames and "
                    f"{len(frameIndices)} frame indices"
                )
            parsedBatch["frameIndices"] = frameIndices
            parsedBatches.append(parsedBatch)

        referencePointCoordinates = (
            VggtReconstructionEvaluator._confidenceFilteredPointCoordinates(
                parsedBatches[referenceBatchIndex]
            )
        )
        referenceDiagonal = VggtReconstructionEvaluator._boundingDiagonal(
            referencePointCoordinates
        )
        if referenceDiagonal <= 1e-8:
            raise ValueError(
                "Reference point cloud has no spatial extent, so Chamfer distances are undefined"
            )
        randomGenerator = np.random.default_rng(VggtReconstructionEvaluator.RANDOM_SEED)
        referenceMetricPoints = VggtReconstructionEvaluator._downsamplePointCoordinates(
            referencePointCoordinates,
            VggtReconstructionEvaluator.METRIC_POINT_COUNT,
            randomGenerator,
        )
        metricRows = []
        for parsedBatch in parsedBatches:
            print(
                f"Scoring batch {parsedBatch['batchIndex']} ({len(parsedBatch['frameIndices'])} frames)..."
            )
            metricRows.append(
                VggtReconstructionEvaluator._scoreParsedBatch(
                    parsedBatch,
                    referenceMetricPoints,
                    referenceBatchIndex,
                    sceneId,
                    randomGenerator,
                )
            )

        outputDirectory = Path(outputDirectoryPath)
        outputDirectory.mkdir(parents=True, exist_ok=True)
        VggtReconstructionEvaluator._writeMetricTable(outputDirectory, metricRows)
        return {
            "outputDirectoryPath": str(outputDirectory),
            "metricRows": metricRows,
        }

    @staticmethod
    def _normalizeFrameIndices(frameIndices: list[int], batchIndex: int) -> list[int]:
        if len(frameIndices) == 0:
            raise ValueError(f"Batch {batchIndex} has no frame indices")
        return [int(frameIndex) for frameIndex in frameIndices]

    @staticmethod
    def _parseVggtPrediction(
        vggtOutputs: dict[str, Any], batchIndex: int
    ) -> dict[str, Any]:
        if "world_points" not in vggtOutputs:
            raise ValueError(
                f"Batch {batchIndex} VGGT outputs must include world_points"
            )
        worldPoints = VggtReconstructionEvaluator._removeSceneBatchDimension(
            VggtReconstructionEvaluator._numpyFromOutputValue(
                vggtOutputs["world_points"]
            ),
            "world_points",
        )
        if worldPoints.ndim != 4 or worldPoints.shape[-1] != 3:
            raise ValueError(
                f"Batch {batchIndex} world_points must have shape (S, H, W, 3), got {worldPoints.shape}"
            )
        frameCount, imageHeight, imageWidth, _ = worldPoints.shape
        confidenceMap = None
        if "world_points_conf" in vggtOutputs:
            confidenceMap = VggtReconstructionEvaluator._removeSceneBatchDimension(
                VggtReconstructionEvaluator._numpyFromOutputValue(
                    vggtOutputs["world_points_conf"]
                ),
                "world_points_conf",
            )
            if confidenceMap.shape != (frameCount, imageHeight, imageWidth):
                raise ValueError(
                    f"Batch {batchIndex} world_points_conf shape {confidenceMap.shape} does not match "
                    f"world_points {(frameCount, imageHeight, imageWidth)}"
                )
        return {
            "batchIndex": batchIndex,
            "frameCount": frameCount,
            "worldPoints": worldPoints.astype(np.float64, copy=False),
            "confidenceMap": (
                None
                if confidenceMap is None
                else confidenceMap.astype(np.float64, copy=False)
            ),
        }

    @staticmethod
    def _confidenceFilteredPointCoordinates(parsedBatch: dict[str, Any]) -> np.ndarray:
        pointCoordinates = parsedBatch["worldPoints"].reshape(-1, 3)
        finitePointMask = np.isfinite(pointCoordinates).all(axis=1)
        confidenceMap = parsedBatch["confidenceMap"]
        if confidenceMap is None:
            filteredPointCoordinates = pointCoordinates[finitePointMask]
        else:
            confidenceValues = confidenceMap.reshape(-1)
            eligibleMask = finitePointMask & np.isfinite(confidenceValues)
            if int(eligibleMask.sum()) < 3:
                raise ValueError(
                    f"Batch {parsedBatch['batchIndex']} has fewer than 3 finite confident points"
                )
            confidenceThreshold = float(
                np.percentile(
                    confidenceValues[eligibleMask],
                    VggtReconstructionEvaluator.CONFIDENCE_KEEP_PERCENTILE,
                )
            )
            filteredPointCoordinates = pointCoordinates[
                eligibleMask & (confidenceValues >= confidenceThreshold)
            ]
        if filteredPointCoordinates.shape[0] < 3:
            raise ValueError(
                f"Batch {parsedBatch['batchIndex']} kept fewer than 3 points at confidence percentile "
                f"{VggtReconstructionEvaluator.CONFIDENCE_KEEP_PERCENTILE}"
            )
        return filteredPointCoordinates

    @staticmethod
    def _scoreParsedBatch(
        parsedBatch: dict[str, Any],
        referenceMetricPoints: np.ndarray,
        referenceBatchIndex: int,
        sceneId: str,
        randomGenerator: np.random.Generator,
    ) -> dict[str, Any]:
        filteredPointCoordinates = (
            VggtReconstructionEvaluator._confidenceFilteredPointCoordinates(parsedBatch)
        )
        finitePointCoordinates = parsedBatch["worldPoints"].reshape(-1, 3)
        finitePointCoordinates = finitePointCoordinates[
            np.isfinite(finitePointCoordinates).all(axis=1)
        ]
        alignmentSourcePoints = VggtReconstructionEvaluator._downsamplePointCoordinates(
            filteredPointCoordinates,
            VggtReconstructionEvaluator.ALIGNMENT_POINT_COUNT,
            randomGenerator,
        )
        alignmentReferencePoints = (
            VggtReconstructionEvaluator._downsamplePointCoordinates(
                referenceMetricPoints,
                VggtReconstructionEvaluator.ALIGNMENT_POINT_COUNT,
                randomGenerator,
            )
        )
        similarityTransform = VggtReconstructionEvaluator._alignSourcePointsToReference(
            alignmentSourcePoints, alignmentReferencePoints
        )
        filteredMetricPoints = VggtReconstructionEvaluator._downsamplePointCoordinates(
            filteredPointCoordinates,
            VggtReconstructionEvaluator.METRIC_POINT_COUNT,
            randomGenerator,
        )
        alignedFilteredPoints = VggtReconstructionEvaluator._applySimilarityTransform(
            filteredMetricPoints, similarityTransform
        )
        accuracyDistances, _accuracyNeighborIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                alignedFilteredPoints, referenceMetricPoints
            )
        )
        completenessDistances, _completenessNeighborIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                referenceMetricPoints, alignedFilteredPoints
            )
        )
        accuracyDistance = float(np.mean(accuracyDistances))
        completenessDistance = float(np.mean(completenessDistances))
        return {
            "sceneId": sceneId,
            "batchIndex": parsedBatch["batchIndex"],
            "frameIndices": ";".join(
                str(frameIndex) for frameIndex in parsedBatch["frameIndices"]
            ),
            "isReferenceIdentity": parsedBatch["batchIndex"] == referenceBatchIndex,
            "referenceBatchIndex": referenceBatchIndex,
            "finitePointCount": int(finitePointCoordinates.shape[0]),
            "keptPointCount": int(filteredPointCoordinates.shape[0]),
            "keptPointFraction": float(
                filteredPointCoordinates.shape[0]
                / max(finitePointCoordinates.shape[0], 1)
            ),
            "alignmentScale": float(np.linalg.norm(similarityTransform[:3, 0])),
            "accuracyDistance": accuracyDistance,
            "completenessDistance": completenessDistance,
            "symmetricChamferDistance": float(
                0.5 * (accuracyDistance + completenessDistance)
            ),
        }

    @staticmethod
    def _alignSourcePointsToReference(
        sourcePoints: np.ndarray, referencePoints: np.ndarray
    ) -> np.ndarray:
        sourceMean = sourcePoints.mean(axis=0)
        referenceMean = referencePoints.mean(axis=0)
        sourceRadius = float(
            np.sqrt(np.mean(np.sum((sourcePoints - sourceMean) ** 2, axis=1)))
        )
        referenceRadius = float(
            np.sqrt(np.mean(np.sum((referencePoints - referenceMean) ** 2, axis=1)))
        )
        initialScale = referenceRadius / max(sourceRadius, 1e-8)
        composedTransform = np.eye(4, dtype=np.float64)
        composedTransform[:3, :3] = initialScale * np.eye(3)
        composedTransform[:3, 3] = referenceMean - initialScale * sourceMean
        alignedPoints = VggtReconstructionEvaluator._applySimilarityTransform(
            sourcePoints, composedTransform
        )
        for _iterationIndex in range(VggtReconstructionEvaluator.ICP_ITERATION_COUNT):
            distances, neighborIndices = (
                VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                    alignedPoints, referencePoints
                )
            )
            inlierMask = distances <= np.percentile(
                distances, VggtReconstructionEvaluator.ICP_INLIER_PERCENTILE
            )
            if int(inlierMask.sum()) < 3:
                break
            incrementalTransform = (
                VggtReconstructionEvaluator._estimateUmeyamaSimilarityTransform(
                    alignedPoints[inlierMask],
                    referencePoints[neighborIndices[inlierMask]],
                    lockScaleToOne=True,
                )
            )
            alignedPoints = VggtReconstructionEvaluator._applySimilarityTransform(
                alignedPoints, incrementalTransform
            )
            composedTransform = incrementalTransform @ composedTransform
        distances, neighborIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                alignedPoints, referencePoints
            )
        )
        inlierMask = distances <= np.percentile(
            distances, VggtReconstructionEvaluator.ICP_INLIER_PERCENTILE
        )
        if int(inlierMask.sum()) >= 3:
            incrementalTransform = (
                VggtReconstructionEvaluator._estimateUmeyamaSimilarityTransform(
                    alignedPoints[inlierMask],
                    referencePoints[neighborIndices[inlierMask]],
                    lockScaleToOne=False,
                )
            )
            composedTransform = incrementalTransform @ composedTransform
        return composedTransform

    @staticmethod
    def _estimateUmeyamaSimilarityTransform(
        sourcePoints: np.ndarray, referencePoints: np.ndarray, lockScaleToOne: bool
    ) -> np.ndarray:
        pointCount = int(sourcePoints.shape[0])
        if pointCount < 3:
            raise ValueError(
                f"Umeyama alignment needs at least 3 point pairs, got {pointCount}"
            )
        sourceMean = sourcePoints.mean(axis=0)
        referenceMean = referencePoints.mean(axis=0)
        sourceCentered = sourcePoints - sourceMean
        referenceCentered = referencePoints - referenceMean
        covariance = (referenceCentered.T @ sourceCentered) / pointCount
        leftSingularVectors, singularValues, rightSingularVectorsTransposed = (
            np.linalg.svd(covariance)
        )
        reflectionCorrection = np.eye(3, dtype=np.float64)
        if (
            np.linalg.det(leftSingularVectors)
            * np.linalg.det(rightSingularVectorsTransposed)
            < 0.0
        ):
            reflectionCorrection[2, 2] = -1.0
        rotation = (
            leftSingularVectors @ reflectionCorrection @ rightSingularVectorsTransposed
        )
        if lockScaleToOne:
            scale = 1.0
        else:
            sourceVariance = float(
                np.mean(np.sum(sourceCentered * sourceCentered, axis=1))
            )
            scale = float(
                np.sum(singularValues * np.diag(reflectionCorrection))
                / max(sourceVariance, 1e-12)
            )
        translation = referenceMean - scale * (rotation @ sourceMean)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = scale * rotation
        transform[:3, 3] = translation
        return transform

    @staticmethod
    def _applySimilarityTransform(
        points: np.ndarray, transform: np.ndarray
    ) -> np.ndarray:
        return points @ transform[:3, :3].T + transform[:3, 3]

    @staticmethod
    def _nearestNeighborDistancesAndIndices(
        sourcePoints: np.ndarray, referencePoints: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        sourceCount = int(sourcePoints.shape[0])
        distances = np.empty(sourceCount, dtype=np.float64)
        neighborIndices = np.empty(sourceCount, dtype=np.int64)
        referenceSquaredNorm = np.sum(referencePoints * referencePoints, axis=1)
        chunkSize = 1024
        for startIndex in range(0, sourceCount, chunkSize):
            block = sourcePoints[startIndex : startIndex + chunkSize]
            squaredDistances = (
                np.sum(block * block, axis=1)[:, None]
                + referenceSquaredNorm[None, :]
                - 2.0 * (block @ referencePoints.T)
            )
            nearestColumn = np.argmin(squaredDistances, axis=1)
            blockRowIndices = np.arange(block.shape[0])
            neighborIndices[startIndex : startIndex + block.shape[0]] = nearestColumn
            distances[startIndex : startIndex + block.shape[0]] = np.sqrt(
                np.maximum(squaredDistances[blockRowIndices, nearestColumn], 0.0)
            )
        return distances, neighborIndices

    @staticmethod
    def _boundingDiagonal(points: np.ndarray) -> float:
        finitePoints = (
            points[np.isfinite(points).all(axis=1)] if points.ndim == 2 else points
        )
        if finitePoints.shape[0] == 0:
            return 0.0
        return float(
            np.linalg.norm(finitePoints.max(axis=0) - finitePoints.min(axis=0))
        )

    @staticmethod
    def _downsamplePointCoordinates(
        pointCoordinates: np.ndarray,
        maximumCount: int,
        randomGenerator: np.random.Generator,
    ) -> np.ndarray:
        if pointCoordinates.shape[0] <= maximumCount:
            return pointCoordinates
        chosenIndices = np.sort(
            randomGenerator.choice(
                pointCoordinates.shape[0], size=maximumCount, replace=False
            )
        )
        return pointCoordinates[chosenIndices]

    @staticmethod
    def _writeMetricTable(
        outputDirectory: Path, metricRows: list[dict[str, Any]]
    ) -> None:
        metricsCsvPath = outputDirectory / "metrics.csv"
        with metricsCsvPath.open("w", encoding="utf-8", newline="") as metricsFile:
            csvWriter = csv.DictWriter(
                metricsFile, fieldnames=VggtReconstructionEvaluator.CSV_FIELD_NAMES
            )
            csvWriter.writeheader()
            for metricRow in metricRows:
                csvWriter.writerow(
                    {
                        fieldName: VggtReconstructionEvaluator._csvValue(
                            metricRow.get(fieldName)
                        )
                        for fieldName in VggtReconstructionEvaluator.CSV_FIELD_NAMES
                    }
                )

    @staticmethod
    def _csvValue(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (bool, np.bool_)):
            return "true" if bool(value) else "false"
        if isinstance(value, (float, np.floating)):
            number = float(value)
            return "" if not np.isfinite(number) else f"{number:.6g}"
        return str(value)

    @staticmethod
    def _removeSceneBatchDimension(
        outputArray: np.ndarray, outputKey: str
    ) -> np.ndarray:
        if outputKey == "world_points_conf" and outputArray.ndim == 4:
            if outputArray.shape[0] != 1:
                raise ValueError(
                    f"{outputKey} has scene batch {outputArray.shape[0]}, expected 1"
                )
            return outputArray[0]
        if outputArray.ndim == 5:
            if outputArray.shape[0] != 1:
                raise ValueError(
                    f"{outputKey} has scene batch {outputArray.shape[0]}, expected 1"
                )
            return outputArray[0]
        return outputArray

    @staticmethod
    def _numpyFromOutputValue(outputValue: Any) -> np.ndarray:
        if isinstance(outputValue, np.ndarray):
            return outputValue.astype(np.float32, copy=False)
        if isinstance(outputValue, torch.Tensor):
            return outputValue.detach().to(dtype=torch.float32, device="cpu").numpy()
        raise TypeError(
            f"Expected a numpy array or torch tensor, got {type(outputValue).__name__}"
        )
