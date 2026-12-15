"""Score VGGT batches against a reference reconstruction and write report figures.

Distances are in the reference cloud's units after a similarity alignment (rotation,
translation, and one uniform scale): meters for metric ground truth, an arbitrary scale
for a VGGT stand-in reference.
Field-of-view errors are in degrees against camera intrinsics. Depth consistency
is the gap between back-projected depth and world_points, divided by that batch's
own point-cloud diagonal, so it can be compared across VGGT's per-batch scale.

formattedDatasetFilePath may be a scene directory, a camera_intrinsics.json file,
or an evaluation manifest. A scene directory uses the camera_intrinsics.json inside
it. An optional evaluation_manifest.json in that directory, or a manifest passed
as the path, may contain:

- sceneId
- cameraIntrinsicsFilePath
- overlapFraction, a single fraction in [0, 1] shared by every batch
- overlapFractions, one fraction per batch
- referencePointCloudFilePath, a .ply used instead of a prediction batch
- groundTruthFramesFilePath, an .npz with frameIndices, depthMaps (S, H, W), cameraToWorldMatrices,
  intrinsicMatrix, and sharedRegionPixelMask on the prediction's pixel grid. When present, each
  output is aligned on same-pixel point pairs instead of ICP (Open3D RANSAC for a robust start,
  then Umeyama refits on the best-matching 80% of pairs), and depth, camera, and shared-region
  scores are added in ground-truth units, plus a median-scaled depth AbsRel that needs no 3D fit
- seriesId, the curve a row is drawn on (default sceneId)
- baselineMeters, the camera baseline used as the trend x axis when every row has one

A prediction dict may set overlapFraction and overrides the manifest for that batch.
Rows accumulate in the output directory: a later run with the same scene, frames,
overlap, and batch index replaces the previous row, then redraws the metric curves.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from Helpers.vggt_batch_scene_reconstructor import VggtBatchSceneReconstructor


class VggtReconstructionEvaluator:
    """Align VGGT world points to a reference and write metrics, static figures, and Plotly HTML."""

    CONFIDENCE_KEEP_PERCENTILE = 50.0
    F_SCORE_DIAGONAL_FRACTION = 0.01
    VOXEL_COUNT_ALONG_DIAGONAL = 40
    ALIGNMENT_POINT_COUNT = 6000
    METRIC_POINT_COUNT = 15000
    PLOT_POINT_COUNT = 8000
    ARROW_COUNT = 350
    DISTANCE_SAMPLE_COUNT = 1200
    ICP_ITERATION_COUNT = 12
    ICP_INLIER_PERCENTILE = 80.0
    PIXEL_MATCHED_ALIGNMENT_KEEP_FRACTION = 0.8
    PIXEL_MATCHED_ALIGNMENT_REFIT_COUNT = 5
    PIXEL_MATCHED_RANSAC_PAIR_COUNT = 100000
    PIXEL_MATCHED_RANSAC_INLIER_DIAGONAL_FRACTION = 0.02
    RANDOM_SEED = 0

    METRIC_CURVES = (
        (
            "filteredSymmetricChamferDistance",
            "Filtered symmetric Chamfer",
            "reference scene scale",
        ),
        (
            "unfilteredPredictionSymmetricChamferDistance",
            "Unfiltered symmetric Chamfer",
            "reference scene scale",
        ),
        ("filteredFScore", "F-score at 1% of diagonal", "fraction of points"),
        (
            "voxelOccupancyIntersectionOverUnion",
            "Voxel occupancy overlap",
            "intersection over union",
        ),
        (
            "meanDepthConsistencyFractionOfDiagonal",
            "Depth vs world points",
            "fraction of batch diagonal",
        ),
        (
            "meanAbsoluteHorizontalFieldOfViewErrorDegrees",
            "Horizontal field-of-view error",
            "degrees",
        ),
        ("forwardSeconds", "Forward pass time", "seconds"),
        (
            "meanConsecutiveRotationDegrees",
            "Mean consecutive rotation",
            "degrees of camera motion",
        ),
    )

    # Filled only when the dataset supplies ground-truth frames on the prediction's pixel grid.
    GROUND_TRUTH_METRIC_CURVES = (
        ("depthAbsoluteRelativeError", "Depth AbsRel", "fraction"),
        ("depthMedianScaledAbsoluteRelativeError", "Depth AbsRel, median scale only", "fraction"),
        ("depthDeltaBelow125", "Depth within 1.25x", "fraction of pixels"),
        ("depthCameraMedianPointErrorMeters", "Depth + camera point error (median)", "ground-truth units"),
        ("pointMapMedianPointErrorMeters", "Point-map point error (median)", "ground-truth units"),
        ("cameraCenterMeanErrorMeters", "Camera center error (mean)", "ground-truth units"),
        ("cameraRotationMeanErrorDegrees", "Camera rotation error (mean)", "degrees"),
        ("sharedRegionDepthAbsoluteRelativeError", "Shared-region depth AbsRel", "fraction"),
        ("sharedRegionMedianPointErrorMeters", "Shared-region point error (median)", "ground-truth units"),
    )
    GROUND_TRUTH_METRIC_FIELD_NAMES = (
        "depthAbsoluteRelativeError",
        "depthMedianScaledAbsoluteRelativeError",
        "depthDeltaBelow125",
        "depthCameraMedianPointErrorMeters",
        "pointMapMedianPointErrorMeters",
        "cameraCenterMeanErrorMeters",
        "cameraRotationMeanErrorDegrees",
        "sharedRegionDepthAbsoluteRelativeError",
        "sharedRegionMedianPointErrorMeters",
    )

    CSV_FIELD_NAMES = (
        "sceneId",
        "seriesId",
        "baselineMeters",
        "batchIndex",
        "frameIndices",
        "overlapFraction",
        "isReferenceIdentity",
        "referenceDescription",
        "finitePointCount",
        "keptPointCount",
        "keptPointFraction",
        "meanWorldPointConfidence",
        "medianWorldPointConfidence",
        "preprocessSeconds",
        "forwardSeconds",
        "postprocessSeconds",
        "inferenceSeconds",
        "meanAbsoluteVerticalFieldOfViewErrorDegrees",
        "meanAbsoluteHorizontalFieldOfViewErrorDegrees",
        "meanDepthConsistencyFractionOfDiagonal",
        "alignmentScale",
        "referenceDiagonal",
        "filteredAccuracyDistance",
        "filteredMedianAccuracyDistance",
        "filteredCompletenessDistance",
        "filteredSymmetricChamferDistance",
        "filteredFScore",
        "unfilteredPredictionSymmetricChamferDistance",
        "voxelOccupancyIntersectionOverUnion",
        "poseAlignmentDisagreementFractionOfDiagonal",
        "meanConsecutiveRotationDegrees",
        *GROUND_TRUTH_METRIC_FIELD_NAMES,
    )

    @staticmethod
    def evaluateVggtPredictionBatches(
        frameIndexBatches: list[list[int]],
        formattedDatasetFilePath: str,
        vggtPredictionBatches: list[dict[str, Any]],
        outputDirectoryPath: str,
        referenceBatchIndex: int = 0,
    ) -> dict[str, Any]:
        """Score each prediction batch, merge the metric table, and write Outputs figures.

        When the dataset has no reference .ply, batch referenceBatchIndex is the
        reference reconstruction. Its geometry scores are an identity check.
        Other batches are similarity-aligned onto it. Re-running with a new
        overlapFraction accumulates rows in the same output directory.
        """
        if len(frameIndexBatches) == 0:
            raise ValueError("frameIndexBatches must contain at least one batch")
        if len(frameIndexBatches) != len(vggtPredictionBatches):
            raise ValueError(
                f"frameIndexBatches has {len(frameIndexBatches)} batches and "
                f"vggtPredictionBatches has {len(vggtPredictionBatches)}"
            )
        normalizedFrameIndexBatches = [
            VggtReconstructionEvaluator._normalizeFrameIndices(frameIndices, batchIndex)
            for batchIndex, frameIndices in enumerate(frameIndexBatches)
        ]
        datasetRecord = VggtReconstructionEvaluator._readFormattedDatasetRecord(
            formattedDatasetFilePath
        )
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
            parsedBatch["overlapFraction"] = (
                VggtReconstructionEvaluator._resolveOverlapFraction(
                    batchIndex,
                    predictionBatch,
                    datasetRecord,
                    len(vggtPredictionBatches),
                )
            )
            parsedBatch["preprocessSeconds"] = (
                VggtReconstructionEvaluator._optionalSeconds(
                    predictionBatch, "preprocessSeconds", batchIndex
                )
            )
            parsedBatch["forwardSeconds"] = (
                VggtReconstructionEvaluator._optionalSeconds(
                    predictionBatch, "forwardSeconds", batchIndex
                )
            )
            parsedBatch["postprocessSeconds"] = (
                VggtReconstructionEvaluator._optionalSeconds(
                    predictionBatch, "postprocessSeconds", batchIndex
                )
            )
            parsedBatches.append(parsedBatch)

        if datasetRecord["referencePointCoordinates"] is not None:
            referencePointCoordinates = datasetRecord["referencePointCoordinates"]
            referenceDescription = (
                f"point cloud file {datasetRecord['referencePointCloudFilePath']}"
            )
            referenceFrameIndices = None
            referenceCameraCenters = None
            referenceBatchIndexUsed = None
        else:
            if referenceBatchIndex < 0 or referenceBatchIndex >= len(parsedBatches):
                raise ValueError(
                    f"referenceBatchIndex must be inside 0..{len(parsedBatches) - 1}, got {referenceBatchIndex}"
                )
            referenceParsedBatch = parsedBatches[referenceBatchIndex]
            referencePointCoordinates = (
                VggtReconstructionEvaluator._confidenceFilteredPointCoordinates(
                    referenceParsedBatch
                )
            )
            referenceDescription = (
                f"prediction batch {referenceBatchIndex} "
                "(same-clip stand-in until a reference cloud is provided)"
            )
            referenceFrameIndices = referenceParsedBatch["frameIndices"]
            referenceCameraCenters = referenceParsedBatch["cameraCenters"]
            referenceBatchIndexUsed = referenceBatchIndex

        referenceDiagonal = VggtReconstructionEvaluator._boundingDiagonal(
            referencePointCoordinates
        )
        if referenceDiagonal <= 1e-8:
            raise ValueError(
                "Reference point cloud has no spatial extent, so overlap and Chamfer thresholds are undefined"
            )
        randomGenerator = np.random.default_rng(VggtReconstructionEvaluator.RANDOM_SEED)
        referenceMetricPoints = VggtReconstructionEvaluator._downsamplePointCoordinates(
            referencePointCoordinates,
            VggtReconstructionEvaluator.METRIC_POINT_COUNT,
            randomGenerator,
        )

        metricRows = []
        plotPayloads = []
        for batchIndex, parsedBatch in enumerate(parsedBatches):
            print(
                f"Scoring batch {batchIndex} ({len(parsedBatch['frameIndices'])} frames)..."
            )
            isReferenceIdentity = (
                referenceBatchIndexUsed is not None
                and batchIndex == referenceBatchIndexUsed
            )
            metricRow, plotPayload = VggtReconstructionEvaluator._scoreParsedBatch(
                parsedBatch,
                referenceMetricPoints,
                referenceDiagonal,
                referenceDescription,
                referenceFrameIndices,
                referenceCameraCenters,
                isReferenceIdentity,
                datasetRecord,
                randomGenerator,
            )
            metricRows.append(metricRow)
            plotPayloads.append(plotPayload)

        outputDirectory = Path(outputDirectoryPath)
        figureDirectory = outputDirectory / "figures"
        figureDirectory.mkdir(parents=True, exist_ok=True)
        mergedMetricRows = VggtReconstructionEvaluator._mergeMetricRows(
            outputDirectory / "metrics.json", metricRows
        )
        VggtReconstructionEvaluator._writeMetricTable(outputDirectory, mergedMetricRows)
        figurePaths = VggtReconstructionEvaluator._writeFigures(
            figureDirectory, mergedMetricRows, plotPayloads, referenceDescription
        )
        resultsSummaryText = VggtReconstructionEvaluator._buildResultsSummary(
            mergedMetricRows, referenceDescription, figurePaths
        )
        summaryPath = outputDirectory / "results_summary.txt"
        summaryPath.write_text(resultsSummaryText, encoding="utf-8")
        return {
            "outputDirectoryPath": str(outputDirectory),
            "metricRows": mergedMetricRows,
            "resultsSummaryText": resultsSummaryText,
            "figurePaths": [str(summaryPath), *figurePaths],
        }

    @staticmethod
    def writeMetricSweep(
        metricsJsonFilePaths: list[str], outputDirectoryPath: str
    ) -> dict[str, Any]:
        """Merge metrics.json tables from several evaluation folders and redraw the curves across all of them.

        For a sweep such as the parallax experiment, where each set is evaluated into its own
        folder: the curves then run across sets, with camera baseline on the x axis when every
        row has one, and one line per series. Writes metrics.csv, metrics.json, figures/ and
        sweep_summary.txt.
        """
        metricRows: list[dict[str, Any]] = []
        for metricsJsonFilePath in metricsJsonFilePaths:
            metricRows.extend(
                json.loads(Path(metricsJsonFilePath).read_text(encoding="utf-8"))
            )
        if len(metricRows) == 0:
            raise ValueError("The metrics.json files contain no metric rows")
        outputDirectory = Path(outputDirectoryPath)
        figureDirectory = outputDirectory / "figures"
        figureDirectory.mkdir(parents=True, exist_ok=True)
        VggtReconstructionEvaluator._writeMetricTable(outputDirectory, metricRows)
        figurePaths = list(
            VggtReconstructionEvaluator._writeMetricCurveFigures(
                figureDirectory, metricRows
            )
        )
        if VggtReconstructionEvaluator._rowsHaveGroundTruthScores(metricRows):
            figurePaths.extend(
                VggtReconstructionEvaluator._writeMetricCurveFigures(
                    figureDirectory,
                    metricRows,
                    VggtReconstructionEvaluator.GROUND_TRUTH_METRIC_CURVES,
                    "ground_truth_metric_curves",
                    "VGGT ground-truth scores",
                )
            )
        summaryText = VggtReconstructionEvaluator._buildSweepSummary(
            metricRows, [str(figurePath) for figurePath in figurePaths]
        )
        summaryPath = outputDirectory / "sweep_summary.txt"
        summaryPath.write_text(summaryText, encoding="utf-8")
        return {
            "outputDirectoryPath": str(outputDirectory),
            "metricRows": metricRows,
            "summaryText": summaryText,
            "figurePaths": [str(summaryPath), *[str(path) for path in figurePaths]],
        }

    @staticmethod
    def _buildSweepSummary(
        metricRows: list[dict[str, Any]], figurePaths: list[str]
    ) -> str:
        scoredRows = VggtReconstructionEvaluator._rowsForTrendPlots(metricRows)
        horizontalAxisLabel, horizontalValues = (
            VggtReconstructionEvaluator._trendHorizontalValues(scoredRows)
        )
        summaryFields = (
            ("depthAbsoluteRelativeError", "depthRel"),
            ("depthMedianScaledAbsoluteRelativeError", "medRel"),
            ("depthCameraMedianPointErrorMeters", "dcErr"),
            ("pointMapMedianPointErrorMeters", "pmErr"),
            ("sharedRegionDepthAbsoluteRelativeError", "shRel"),
            ("cameraCenterMeanErrorMeters", "camErr"),
            ("filteredSymmetricChamferDistance", "chamfer"),
        )
        lines = [
            "VGGT sweep summary",
            f"Rows: {len(scoredRows)}",
            f"Horizontal axis: {horizontalAxisLabel}",
            "Ground-truth columns are in ground-truth units after one robust pixel-matched alignment per reconstruction; medRel uses median depth scaling only.",
            "",
            f"{'series':>10} {'x':>8} "
            + " ".join(f"{columnName:>9}" for _fieldName, columnName in summaryFields),
        ]
        for horizontalValue, metricRow in sorted(
            zip(horizontalValues, scoredRows),
            key=lambda pair: (
                VggtReconstructionEvaluator._seriesIdOfRow(pair[1]),
                pair[0],
            ),
        ):
            lines.append(
                f"{VggtReconstructionEvaluator._seriesIdOfRow(metricRow):>10} {horizontalValue:>8.4g} "
                + " ".join(
                    f"{VggtReconstructionEvaluator._summaryNumber(metricRow.get(fieldName)):>9}"
                    for fieldName, _columnName in summaryFields
                )
            )
        lines.extend(
            ["", f"Pearson r with {horizontalAxisLabel.lower()} across all rows"]
        )
        for fieldName, curveTitle, _unit in (
            VggtReconstructionEvaluator.METRIC_CURVES
            + VggtReconstructionEvaluator.GROUND_TRUTH_METRIC_CURVES
        ):
            correlation = VggtReconstructionEvaluator._pearsonCorrelation(
                horizontalValues,
                [metricRow.get(fieldName) for metricRow in scoredRows],
            )
            if correlation is not None:
                lines.append(f"  {curveTitle}: r = {correlation:.2f}")
        lines.extend(["", "Figures", *figurePaths])
        return "\n".join(lines) + "\n"

    @staticmethod
    def _normalizeFrameIndices(frameIndices: list[int], batchIndex: int) -> list[int]:
        if len(frameIndices) == 0:
            raise ValueError(f"Batch {batchIndex} has no frame indices")
        return [int(frameIndex) for frameIndex in frameIndices]

    @staticmethod
    def _optionalSeconds(
        predictionBatch: dict[str, Any], fieldName: str, batchIndex: int
    ) -> float | None:
        if fieldName not in predictionBatch or predictionBatch[fieldName] is None:
            return None
        seconds = float(predictionBatch[fieldName])
        if not np.isfinite(seconds) or seconds < 0.0:
            raise ValueError(
                f"Batch {batchIndex} {fieldName} must be a non-negative finite number, got {predictionBatch[fieldName]}"
            )
        return seconds

    @staticmethod
    def _resolveOverlapFraction(
        batchIndex: int,
        predictionBatch: dict[str, Any],
        datasetRecord: dict[str, Any],
        batchCount: int,
    ) -> float | None:
        if (
            "overlapFraction" in predictionBatch
            and predictionBatch["overlapFraction"] is not None
        ):
            return VggtReconstructionEvaluator._validateOverlapFraction(
                predictionBatch["overlapFraction"], f"batch {batchIndex}"
            )
        overlapFractions = datasetRecord["overlapFractions"]
        if overlapFractions is not None:
            if len(overlapFractions) != batchCount:
                raise ValueError(
                    f"Manifest overlapFractions has length {len(overlapFractions)} and there are {batchCount} batches"
                )
            return VggtReconstructionEvaluator._validateOverlapFraction(
                overlapFractions[batchIndex], f"overlapFractions[{batchIndex}]"
            )
        if datasetRecord["overlapFraction"] is not None:
            return datasetRecord["overlapFraction"]
        return None

    @staticmethod
    def _validateOverlapFraction(overlapFraction: Any, sourceName: str) -> float:
        overlapValue = float(overlapFraction)
        if not np.isfinite(overlapValue) or overlapValue < 0.0 or overlapValue > 1.0:
            raise ValueError(
                f"{sourceName} overlapFraction must be a fraction in [0, 1], got {overlapFraction}"
            )
        return overlapValue

    @staticmethod
    def _readFormattedDatasetRecord(formattedDatasetFilePath: str) -> dict[str, Any]:
        datasetPath = Path(formattedDatasetFilePath)
        if not datasetPath.exists():
            raise FileNotFoundError(
                f"Formatted dataset path does not exist: {datasetPath}"
            )
        if datasetPath.is_dir():
            manifestPath = datasetPath / "evaluation_manifest.json"
            if manifestPath.exists():
                return VggtReconstructionEvaluator._readEvaluationManifest(
                    manifestPath, datasetPath
                )
            intrinsicsPath = datasetPath / "camera_intrinsics.json"
            if not intrinsicsPath.exists():
                raise FileNotFoundError(
                    f"Scene directory has no camera_intrinsics.json: {datasetPath}"
                )
            return {
                "sceneId": datasetPath.name,
                "cameraIntrinsics": VggtReconstructionEvaluator._readCameraIntrinsics(
                    intrinsicsPath
                ),
                "overlapFraction": None,
                "overlapFractions": None,
                "referencePointCoordinates": None,
                "referencePointCloudFilePath": None,
                "seriesId": None,
                "baselineMeters": None,
                "groundTruthFrames": None,
            }
        payload = json.loads(datasetPath.read_text(encoding="utf-8"))
        if "full_resolution" in payload:
            return {
                "sceneId": datasetPath.parent.name,
                "cameraIntrinsics": VggtReconstructionEvaluator._cameraIntrinsicsFromPayload(
                    payload
                ),
                "overlapFraction": None,
                "overlapFractions": None,
                "referencePointCoordinates": None,
                "referencePointCloudFilePath": None,
                "seriesId": None,
                "baselineMeters": None,
                "groundTruthFrames": None,
            }
        return VggtReconstructionEvaluator._readEvaluationManifest(
            datasetPath, datasetPath.parent
        )

    @staticmethod
    def _readEvaluationManifest(
        manifestPath: Path, defaultSceneDirectory: Path
    ) -> dict[str, Any]:
        payload = json.loads(manifestPath.read_text(encoding="utf-8"))
        sceneId = str(payload.get("sceneId", defaultSceneDirectory.name))
        intrinsicsPath = payload.get("cameraIntrinsicsFilePath")
        if intrinsicsPath is None:
            intrinsicsPath = defaultSceneDirectory / "camera_intrinsics.json"
        else:
            intrinsicsPath = Path(intrinsicsPath)
            if not intrinsicsPath.is_absolute():
                intrinsicsPath = manifestPath.parent / intrinsicsPath
        cameraIntrinsics = None
        if Path(intrinsicsPath).exists():
            cameraIntrinsics = VggtReconstructionEvaluator._readCameraIntrinsics(
                Path(intrinsicsPath)
            )
        overlapFraction = None
        if payload.get("overlapFraction") is not None:
            overlapFraction = VggtReconstructionEvaluator._validateOverlapFraction(
                payload["overlapFraction"], "manifest"
            )
        overlapFractions = payload.get("overlapFractions")
        referencePointCloudFilePath = payload.get("referencePointCloudFilePath")
        referencePointCoordinates = None
        resolvedReferencePath = None
        if referencePointCloudFilePath:
            resolvedReferencePath = Path(referencePointCloudFilePath)
            if not resolvedReferencePath.is_absolute():
                resolvedReferencePath = manifestPath.parent / resolvedReferencePath
            referenceCloud = o3d.io.read_point_cloud(str(resolvedReferencePath))
            referencePointCoordinates = np.asarray(
                referenceCloud.points, dtype=np.float64
            )
            finiteRows = np.isfinite(referencePointCoordinates).all(axis=1)
            referencePointCoordinates = referencePointCoordinates[finiteRows]
            if referencePointCoordinates.shape[0] < 3:
                raise ValueError(
                    f"Reference point cloud has fewer than 3 finite points: {resolvedReferencePath}"
                )
        groundTruthFrames = None
        groundTruthFramesFilePath = payload.get("groundTruthFramesFilePath")
        if groundTruthFramesFilePath:
            resolvedGroundTruthFramesPath = Path(groundTruthFramesFilePath)
            if not resolvedGroundTruthFramesPath.is_absolute():
                resolvedGroundTruthFramesPath = (
                    manifestPath.parent / resolvedGroundTruthFramesPath
                )
            with np.load(resolvedGroundTruthFramesPath) as groundTruthArrays:
                groundTruthFrames = {
                    arrayName: groundTruthArrays[arrayName]
                    for arrayName in groundTruthArrays.files
                }
        return {
            "sceneId": sceneId,
            "cameraIntrinsics": cameraIntrinsics,
            "overlapFraction": overlapFraction,
            "overlapFractions": overlapFractions,
            "referencePointCoordinates": referencePointCoordinates,
            "referencePointCloudFilePath": (
                None if resolvedReferencePath is None else str(resolvedReferencePath)
            ),
            "seriesId": payload.get("seriesId"),
            "baselineMeters": payload.get("baselineMeters"),
            "groundTruthFrames": groundTruthFrames,
        }

    @staticmethod
    def _readCameraIntrinsics(intrinsicsPath: Path) -> dict[str, float]:
        return VggtReconstructionEvaluator._cameraIntrinsicsFromPayload(
            json.loads(intrinsicsPath.read_text(encoding="utf-8"))
        )

    @staticmethod
    def _cameraIntrinsicsFromPayload(payload: dict[str, Any]) -> dict[str, float]:
        fullResolution = payload["full_resolution"]
        return {
            "width": float(fullResolution["width"]),
            "height": float(fullResolution["height"]),
            "fx": float(fullResolution["fx"]),
            "fy": float(fullResolution["fy"]),
        }

    @staticmethod
    def _parseVggtPrediction(
        vggtOutputs: dict[str, Any], batchIndex: int
    ) -> dict[str, Any]:
        if "world_points" not in vggtOutputs or "pose_enc" not in vggtOutputs:
            raise ValueError(
                f"Batch {batchIndex} VGGT outputs must include world_points and pose_enc"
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
                    f"Batch {batchIndex} world_points_conf shape {confidenceMap.shape} does not match world_points "
                    f"{(frameCount, imageHeight, imageWidth)}"
                )
        depthMaps = None
        if "depth" in vggtOutputs:
            depthMaps = VggtReconstructionEvaluator._depthMapsFromOutput(
                VggtReconstructionEvaluator._removeSceneBatchDimension(
                    VggtReconstructionEvaluator._numpyFromOutputValue(
                        vggtOutputs["depth"]
                    ),
                    "depth",
                ),
                frameCount,
                imageHeight,
                imageWidth,
                batchIndex,
            )
        images = None
        if "images" in vggtOutputs:
            images = VggtReconstructionEvaluator._removeSceneBatchDimension(
                VggtReconstructionEvaluator._numpyFromOutputValue(
                    vggtOutputs["images"]
                ),
                "images",
            )
        poseEncoding = VggtReconstructionEvaluator._numpyFromOutputValue(
            vggtOutputs["pose_enc"]
        )
        if poseEncoding.ndim == 3:
            if poseEncoding.shape[0] != 1:
                raise ValueError(
                    f"Batch {batchIndex} pose_enc has scene batch {poseEncoding.shape[0]}, expected 1"
                )
            poseEncoding = poseEncoding[0]
        if poseEncoding.shape != (frameCount, 9):
            raise ValueError(
                f"Batch {batchIndex} pose_enc must have shape ({frameCount}, 9), got {poseEncoding.shape}"
            )
        cameraToWorldMatrices = (
            VggtBatchSceneReconstructor.extractCameraExtrinsicMatrices(vggtOutputs)
        )
        if len(cameraToWorldMatrices) != frameCount:
            raise ValueError(
                f"Batch {batchIndex} produced {len(cameraToWorldMatrices)} poses for {frameCount} frames"
            )
        return {
            "batchIndex": batchIndex,
            "frameCount": frameCount,
            "imageHeight": int(imageHeight),
            "imageWidth": int(imageWidth),
            "worldPoints": worldPoints.astype(np.float64, copy=False),
            "confidenceMap": (
                None
                if confidenceMap is None
                else confidenceMap.astype(np.float64, copy=False)
            ),
            "depthMaps": depthMaps,
            "images": images,
            "poseEncoding": poseEncoding.astype(np.float64, copy=False),
            "cameraToWorldMatrices": cameraToWorldMatrices,
            "cameraCenters": np.stack(
                [matrix[:3, 3] for matrix in cameraToWorldMatrices], axis=0
            ),
        }

    @staticmethod
    def _depthMapsFromOutput(
        depthArray: np.ndarray,
        frameCount: int,
        imageHeight: int,
        imageWidth: int,
        batchIndex: int,
    ) -> np.ndarray:
        if depthArray.ndim == 4 and depthArray.shape[-1] == 1:
            depthArray = depthArray[..., 0]
        if depthArray.shape != (frameCount, imageHeight, imageWidth):
            raise ValueError(
                f"Batch {batchIndex} depth must have shape {(frameCount, imageHeight, imageWidth)} or with a trailing 1, "
                f"got {depthArray.shape}"
            )
        return depthArray.astype(np.float64, copy=False)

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
        referenceDiagonal: float,
        referenceDescription: str,
        referenceFrameIndices: list[int] | None,
        referenceCameraCenters: np.ndarray | None,
        isReferenceIdentity: bool,
        datasetRecord: dict[str, Any],
        randomGenerator: np.random.Generator,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        filteredPointCoordinates = (
            VggtReconstructionEvaluator._confidenceFilteredPointCoordinates(parsedBatch)
        )
        finitePointCoordinates = parsedBatch["worldPoints"].reshape(-1, 3)
        finitePointMask = np.isfinite(finitePointCoordinates).all(axis=1)
        finitePointCoordinates = finitePointCoordinates[finitePointMask]
        groundTruthScores = dict.fromkeys(
            VggtReconstructionEvaluator.GROUND_TRUTH_METRIC_FIELD_NAMES
        )
        if datasetRecord["groundTruthFrames"] is not None:
            # Same-pixel pairs give an exact alignment, so ICP is not needed.
            groundTruthScores, similarityTransform = (
                VggtReconstructionEvaluator._scoreAgainstGroundTruthFrames(
                    parsedBatch, datasetRecord["groundTruthFrames"]
                )
            )
        else:
            alignmentSourcePoints = (
                VggtReconstructionEvaluator._downsamplePointCoordinates(
                    filteredPointCoordinates,
                    VggtReconstructionEvaluator.ALIGNMENT_POINT_COUNT,
                    randomGenerator,
                )
            )
            alignmentReferencePoints = (
                VggtReconstructionEvaluator._downsamplePointCoordinates(
                    referenceMetricPoints,
                    VggtReconstructionEvaluator.ALIGNMENT_POINT_COUNT,
                    randomGenerator,
                )
            )
            similarityTransform = (
                VggtReconstructionEvaluator._alignSourcePointsToReference(
                    alignmentSourcePoints, alignmentReferencePoints
                )
            )
        filteredMetricPoints = VggtReconstructionEvaluator._downsamplePointCoordinates(
            filteredPointCoordinates,
            VggtReconstructionEvaluator.METRIC_POINT_COUNT,
            randomGenerator,
        )
        alignedFilteredPoints = VggtReconstructionEvaluator._applySimilarityTransform(
            filteredMetricPoints, similarityTransform
        )
        filteredAccuracyDistances, _filteredAccuracyIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                alignedFilteredPoints, referenceMetricPoints
            )
        )
        filteredCompletenessDistances, _filteredCompletenessIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                referenceMetricPoints, alignedFilteredPoints
            )
        )
        unfilteredMetricPoints = (
            VggtReconstructionEvaluator._downsamplePointCoordinates(
                finitePointCoordinates,
                VggtReconstructionEvaluator.METRIC_POINT_COUNT,
                randomGenerator,
            )
        )
        alignedUnfilteredPoints = VggtReconstructionEvaluator._applySimilarityTransform(
            unfilteredMetricPoints, similarityTransform
        )
        unfilteredAccuracyDistances, _unfilteredAccuracyIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                alignedUnfilteredPoints, referenceMetricPoints
            )
        )
        unfilteredCompletenessDistances, _unfilteredCompletenessIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                referenceMetricPoints, alignedUnfilteredPoints
            )
        )
        scoreThreshold = (
            VggtReconstructionEvaluator.F_SCORE_DIAGONAL_FRACTION * referenceDiagonal
        )
        filteredPrecision = float(np.mean(filteredAccuracyDistances <= scoreThreshold))
        filteredRecall = float(np.mean(filteredCompletenessDistances <= scoreThreshold))
        filteredFScore = (
            0.0
            if filteredPrecision + filteredRecall == 0.0
            else (
                2.0
                * filteredPrecision
                * filteredRecall
                / (filteredPrecision + filteredRecall)
            )
        )
        confidenceValues = (
            None
            if parsedBatch["confidenceMap"] is None
            else parsedBatch["confidenceMap"].reshape(-1)[finitePointMask]
        )
        preprocessSeconds = parsedBatch["preprocessSeconds"]
        forwardSeconds = parsedBatch["forwardSeconds"]
        postprocessSeconds = parsedBatch["postprocessSeconds"]
        inferenceSeconds = None
        if (
            preprocessSeconds is not None
            and forwardSeconds is not None
            and postprocessSeconds is not None
        ):
            inferenceSeconds = preprocessSeconds + forwardSeconds + postprocessSeconds
        verticalFieldOfViewError, horizontalFieldOfViewError = (
            VggtReconstructionEvaluator._fieldOfViewErrorsDegrees(
                parsedBatch["poseEncoding"], datasetRecord["cameraIntrinsics"]
            )
        )
        depthConsistencyFraction, depthStrip = (
            VggtReconstructionEvaluator._depthConsistencyFractionAndStrip(parsedBatch)
        )
        poseDisagreementFraction = (
            VggtReconstructionEvaluator._poseAlignmentDisagreementFraction(
                parsedBatch["cameraCenters"],
                referenceCameraCenters,
                parsedBatch["frameIndices"],
                referenceFrameIndices,
                similarityTransform,
                referenceDiagonal,
            )
        )
        sampleCount = min(
            VggtReconstructionEvaluator.DISTANCE_SAMPLE_COUNT,
            filteredAccuracyDistances.shape[0],
        )
        sampleIndices = np.linspace(
            0, filteredAccuracyDistances.shape[0] - 1, sampleCount, dtype=np.int64
        )
        plotPointCoordinates, plotResidualDistances = (
            VggtReconstructionEvaluator._plotPointSample(
                alignedFilteredPoints, filteredAccuracyDistances, randomGenerator
            )
        )
        arrowStarts, arrowEnds = VggtReconstructionEvaluator._residualArrowSegments(
            plotPointCoordinates, referenceMetricPoints, randomGenerator
        )
        metricRow = {
            "sceneId": datasetRecord["sceneId"],
            "seriesId": datasetRecord["seriesId"] or datasetRecord["sceneId"],
            "baselineMeters": datasetRecord["baselineMeters"],
            "batchIndex": parsedBatch["batchIndex"],
            "frameIndices": ";".join(
                str(frameIndex) for frameIndex in parsedBatch["frameIndices"]
            ),
            "overlapFraction": parsedBatch["overlapFraction"],
            "isReferenceIdentity": isReferenceIdentity,
            "referenceDescription": referenceDescription,
            "finitePointCount": int(finitePointCoordinates.shape[0]),
            "keptPointCount": int(filteredPointCoordinates.shape[0]),
            "keptPointFraction": float(
                filteredPointCoordinates.shape[0]
                / max(finitePointCoordinates.shape[0], 1)
            ),
            "meanWorldPointConfidence": (
                None
                if confidenceValues is None or confidenceValues.size == 0
                else float(np.mean(confidenceValues))
            ),
            "medianWorldPointConfidence": (
                None
                if confidenceValues is None or confidenceValues.size == 0
                else float(np.median(confidenceValues))
            ),
            "preprocessSeconds": preprocessSeconds,
            "forwardSeconds": forwardSeconds,
            "postprocessSeconds": postprocessSeconds,
            "inferenceSeconds": inferenceSeconds,
            "meanAbsoluteVerticalFieldOfViewErrorDegrees": verticalFieldOfViewError,
            "meanAbsoluteHorizontalFieldOfViewErrorDegrees": horizontalFieldOfViewError,
            "meanDepthConsistencyFractionOfDiagonal": depthConsistencyFraction,
            "alignmentScale": float(np.linalg.norm(similarityTransform[:3, 0])),
            "referenceDiagonal": referenceDiagonal,
            "filteredAccuracyDistance": float(np.mean(filteredAccuracyDistances)),
            "filteredMedianAccuracyDistance": float(
                np.median(filteredAccuracyDistances)
            ),
            "filteredCompletenessDistance": float(
                np.mean(filteredCompletenessDistances)
            ),
            "filteredSymmetricChamferDistance": float(
                0.5
                * (
                    np.mean(filteredAccuracyDistances)
                    + np.mean(filteredCompletenessDistances)
                )
            ),
            "filteredFScore": float(filteredFScore),
            "unfilteredPredictionSymmetricChamferDistance": float(
                0.5
                * (
                    np.mean(unfilteredAccuracyDistances)
                    + np.mean(unfilteredCompletenessDistances)
                )
            ),
            "voxelOccupancyIntersectionOverUnion": VggtReconstructionEvaluator._voxelOccupancyIntersectionOverUnion(
                alignedFilteredPoints, referenceMetricPoints, referenceDiagonal
            ),
            "poseAlignmentDisagreementFractionOfDiagonal": poseDisagreementFraction,
            "meanConsecutiveRotationDegrees": VggtReconstructionEvaluator._meanConsecutiveRotationDegrees(
                parsedBatch["cameraToWorldMatrices"]
            ),
            **groundTruthScores,
            "accuracyDistanceSamples": [
                float(distance) for distance in filteredAccuracyDistances[sampleIndices]
            ],
        }
        plotPayload = {
            "batchIndex": parsedBatch["batchIndex"],
            "sceneId": datasetRecord["sceneId"],
            "overlapFraction": parsedBatch["overlapFraction"],
            "isReferenceIdentity": isReferenceIdentity,
            "frameIndices": metricRow["frameIndices"],
            "alignedPointCoordinates": plotPointCoordinates,
            "residualDistances": plotResidualDistances,
            "arrowStarts": arrowStarts,
            "arrowEnds": arrowEnds,
            "alignedCameraCenters": VggtReconstructionEvaluator._applySimilarityTransform(
                parsedBatch["cameraCenters"], similarityTransform
            ),
            "depthStrip": depthStrip,
            "filteredSymmetricChamferDistance": metricRow[
                "filteredSymmetricChamferDistance"
            ],
        }
        return metricRow, plotPayload

    @staticmethod
    def _scoreAgainstGroundTruthFrames(
        parsedBatch: dict[str, Any], groundTruthFrames: dict[str, np.ndarray]
    ) -> tuple[dict[str, float | None], np.ndarray]:
        """Score a batch pixel by pixel against ground-truth depth and cameras on the same pixel grid.

        Every predicted pixel is paired with the ground-truth point unprojected from the same
        pixel, so each output (depth with cameras, and the point map) gets a robust similarity
        alignment with no ICP: Open3D RANSAC, then trimmed Umeyama refits. Returns the scores,
        in ground-truth units, and the point-map transform that the Chamfer-style scores reuse.
        """
        frameCount = parsedBatch["frameCount"]
        imageHeight = parsedBatch["imageHeight"]
        imageWidth = parsedBatch["imageWidth"]
        groundTruthFrameIndices = [
            int(frameIndex) for frameIndex in groundTruthFrames["frameIndices"]
        ]
        if groundTruthFrameIndices != parsedBatch["frameIndices"]:
            raise ValueError(
                f"Ground-truth frames {groundTruthFrameIndices} do not match batch "
                f"{parsedBatch['batchIndex']} frame indices {parsedBatch['frameIndices']}"
            )
        groundTruthDepthMaps = groundTruthFrames["depthMaps"].astype(np.float64)
        if groundTruthDepthMaps.shape != (frameCount, imageHeight, imageWidth):
            raise ValueError(
                f"Ground-truth depth pixel grid {groundTruthDepthMaps.shape[1:]} does not match the "
                f"prediction pixel grid {(imageHeight, imageWidth)}; pixel-matched scoring needs the same grid"
            )
        if parsedBatch["depthMaps"] is None:
            raise ValueError(
                f"Batch {parsedBatch['batchIndex']} has no depth output to score against ground truth"
            )
        groundTruthCameraToWorld = groundTruthFrames["cameraToWorldMatrices"].astype(
            np.float64
        )
        groundTruthWorldPoints = unproject_depth_map_to_point_map(
            groundTruthDepthMaps[..., None],
            np.linalg.inv(groundTruthCameraToWorld)[:, :3, :],
            np.broadcast_to(
                groundTruthFrames["intrinsicMatrix"].astype(np.float64),
                (frameCount, 3, 3),
            ),
        )
        predictedWorldToCamera, predictedIntrinsics = pose_encoding_to_extri_intri(
            torch.from_numpy(parsedBatch["poseEncoding"][None]),
            image_size_hw=(imageHeight, imageWidth),
            build_intrinsics=True,
        )
        depthCameraWorldPoints = unproject_depth_map_to_point_map(
            parsedBatch["depthMaps"][..., None],
            predictedWorldToCamera[0].numpy(),
            predictedIntrinsics[0].numpy(),
        )
        validPixelMask = (
            np.isfinite(groundTruthDepthMaps)
            & (groundTruthDepthMaps > 0.0)
            & np.isfinite(depthCameraWorldPoints).all(axis=-1)
            & np.isfinite(parsedBatch["worldPoints"]).all(axis=-1)
        )
        if int(validPixelMask.sum()) < 3:
            raise ValueError(
                f"Batch {parsedBatch['batchIndex']} has fewer than 3 pixels with ground-truth depth"
            )
        matchedGroundTruthPoints = groundTruthWorldPoints[validPixelMask]
        depthCameraTransform = (
            VggtReconstructionEvaluator._estimatePixelMatchedSimilarityTransform(
                depthCameraWorldPoints[validPixelMask], matchedGroundTruthPoints
            )
        )
        pointMapTransform = (
            VggtReconstructionEvaluator._estimatePixelMatchedSimilarityTransform(
                parsedBatch["worldPoints"][validPixelMask], matchedGroundTruthPoints
            )
        )
        depthCameraPointErrors = np.linalg.norm(
            VggtReconstructionEvaluator._applySimilarityTransform(
                depthCameraWorldPoints.reshape(-1, 3), depthCameraTransform
            ).reshape(depthCameraWorldPoints.shape)
            - groundTruthWorldPoints,
            axis=-1,
        )
        pointMapPointErrors = np.linalg.norm(
            VggtReconstructionEvaluator._applySimilarityTransform(
                parsedBatch["worldPoints"][validPixelMask], pointMapTransform
            )
            - matchedGroundTruthPoints,
            axis=1,
        )
        depthScale = float(np.cbrt(np.linalg.det(depthCameraTransform[:3, :3])))
        depthRatios = (
            depthScale
            * parsedBatch["depthMaps"]
            / np.where(validPixelMask, groundTruthDepthMaps, 1.0)
        )
        # Alignment-free cross-check: one median depth scale per reconstruction, no 3D fit.
        medianDepthScale = float(
            np.median(
                groundTruthDepthMaps[validPixelMask]
                / parsedBatch["depthMaps"][validPixelMask]
            )
        )
        alignmentRotation = depthCameraTransform[:3, :3] / depthScale
        alignedCameraCenters = VggtReconstructionEvaluator._applySimilarityTransform(
            parsedBatch["cameraCenters"], depthCameraTransform
        )
        rotationErrorDegrees = []
        for predictedCameraToWorld, groundTruthMatrix in zip(
            parsedBatch["cameraToWorldMatrices"], groundTruthCameraToWorld
        ):
            relativeRotation = (
                alignmentRotation @ predictedCameraToWorld[:3, :3]
            ).T @ groundTruthMatrix[:3, :3]
            cosine = float((np.trace(relativeRotation) - 1.0) / 2.0)
            rotationErrorDegrees.append(
                float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
            )
        sharedPixelMask = validPixelMask & groundTruthFrames.get(
            "sharedRegionPixelMask", np.zeros_like(validPixelMask)
        ).astype(bool)
        hasSharedPixels = bool(sharedPixelMask.any())
        groundTruthScores = {
            "depthAbsoluteRelativeError": float(
                np.mean(np.abs(depthRatios[validPixelMask] - 1.0))
            ),
            "depthMedianScaledAbsoluteRelativeError": float(
                np.mean(
                    np.abs(
                        medianDepthScale
                        * parsedBatch["depthMaps"][validPixelMask]
                        / groundTruthDepthMaps[validPixelMask]
                        - 1.0
                    )
                )
            ),
            "depthDeltaBelow125": float(
                np.mean(
                    np.maximum(
                        depthRatios[validPixelMask], 1.0 / depthRatios[validPixelMask]
                    )
                    < 1.25
                )
            ),
            "depthCameraMedianPointErrorMeters": float(
                np.median(depthCameraPointErrors[validPixelMask])
            ),
            "pointMapMedianPointErrorMeters": float(np.median(pointMapPointErrors)),
            "cameraCenterMeanErrorMeters": float(
                np.mean(
                    np.linalg.norm(
                        alignedCameraCenters - groundTruthCameraToWorld[:, :3, 3],
                        axis=1,
                    )
                )
            ),
            "cameraRotationMeanErrorDegrees": float(np.mean(rotationErrorDegrees)),
            "sharedRegionDepthAbsoluteRelativeError": (
                float(np.mean(np.abs(depthRatios[sharedPixelMask] - 1.0)))
                if hasSharedPixels
                else None
            ),
            "sharedRegionMedianPointErrorMeters": (
                float(np.median(depthCameraPointErrors[sharedPixelMask]))
                if hasSharedPixels
                else None
            ),
        }
        return groundTruthScores, pointMapTransform

    @staticmethod
    def _estimatePixelMatchedSimilarityTransform(
        sourcePoints: np.ndarray, referencePoints: np.ndarray
    ) -> np.ndarray:
        """Robust similarity fit between point pairs that share a pixel.

        Open3D RANSAC over the pairs gives the starting alignment; then Open3D's Umeyama fit is
        refit PIXEL_MATCHED_ALIGNMENT_REFIT_COUNT times on the pairs whose residuals are in the
        best PIXEL_MATCHED_ALIGNMENT_KEEP_FRACTION. A plain least-squares fit is pulled toward
        badly predicted regions (windows, far walls), which sit far away and weigh heavily.
        """
        similarityTransform = (
            VggtReconstructionEvaluator._initialSimilarityTransformWithOpen3dRansac(
                sourcePoints, referencePoints
            )
        )
        for _refitIndex in range(
            VggtReconstructionEvaluator.PIXEL_MATCHED_ALIGNMENT_REFIT_COUNT
        ):
            residualDistances = np.linalg.norm(
                VggtReconstructionEvaluator._applySimilarityTransform(
                    sourcePoints, similarityTransform
                )
                - referencePoints,
                axis=1,
            )
            keptPairMask = residualDistances <= np.quantile(
                residualDistances,
                VggtReconstructionEvaluator.PIXEL_MATCHED_ALIGNMENT_KEEP_FRACTION,
            )
            similarityTransform = (
                VggtReconstructionEvaluator._fitUmeyamaSimilarityTransformWithOpen3d(
                    sourcePoints[keptPairMask], referencePoints[keptPairMask]
                )
            )
        return similarityTransform

    @staticmethod
    def _initialSimilarityTransformWithOpen3dRansac(
        sourcePoints: np.ndarray, referencePoints: np.ndarray
    ) -> np.ndarray:
        """Open3D RANSAC over a seeded sample of same-pixel pairs, so a wrong region cannot capture the start."""
        randomGenerator = np.random.default_rng(VggtReconstructionEvaluator.RANDOM_SEED)
        sampledPairIndices = randomGenerator.choice(
            sourcePoints.shape[0],
            min(
                sourcePoints.shape[0],
                VggtReconstructionEvaluator.PIXEL_MATCHED_RANSAC_PAIR_COUNT,
            ),
            replace=False,
        )
        inlierDistance = (
            VggtReconstructionEvaluator.PIXEL_MATCHED_RANSAC_INLIER_DIAGONAL_FRACTION
            * VggtReconstructionEvaluator._boundingDiagonal(referencePoints)
        )
        pairIndices = np.arange(sampledPairIndices.shape[0], dtype=np.int32)
        o3d.utility.random.seed(VggtReconstructionEvaluator.RANDOM_SEED)
        ransacResult = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
            o3d.geometry.PointCloud(
                o3d.utility.Vector3dVector(
                    sourcePoints[sampledPairIndices].astype(np.float64)
                )
            ),
            o3d.geometry.PointCloud(
                o3d.utility.Vector3dVector(
                    referencePoints[sampledPairIndices].astype(np.float64)
                )
            ),
            o3d.utility.Vector2iVector(np.column_stack([pairIndices, pairIndices])),
            inlierDistance,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(
                with_scaling=True
            ),
            3,
            [],
            o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
        )
        if ransacResult.fitness <= 0.0:
            return VggtReconstructionEvaluator._fitUmeyamaSimilarityTransformWithOpen3d(
                sourcePoints, referencePoints
            )
        return np.asarray(ransacResult.transformation, dtype=np.float64)

    @staticmethod
    def _fitUmeyamaSimilarityTransformWithOpen3d(
        sourcePoints: np.ndarray, referencePoints: np.ndarray
    ) -> np.ndarray:
        """Open3D's Umeyama fit (scale, rotation, translation) between paired points."""
        pairIndices = np.arange(sourcePoints.shape[0], dtype=np.int32)
        return np.asarray(
            o3d.pipelines.registration.TransformationEstimationPointToPoint(
                with_scaling=True
            ).compute_transformation(
                o3d.geometry.PointCloud(
                    o3d.utility.Vector3dVector(sourcePoints.astype(np.float64))
                ),
                o3d.geometry.PointCloud(
                    o3d.utility.Vector3dVector(referencePoints.astype(np.float64))
                ),
                o3d.utility.Vector2iVector(np.column_stack([pairIndices, pairIndices])),
            ),
            dtype=np.float64,
        )

    @staticmethod
    def _expectedFieldOfViewDegrees(
        cameraIntrinsics: dict[str, float] | None,
    ) -> tuple[float, float] | None:
        if cameraIntrinsics is None:
            return None
        targetSize = VggtBatchSceneReconstructor.VGGT_PREPROCESS_IMAGE_SIZE
        patchSize = VggtBatchSceneReconstructor.VGGT_PATCH_SIZE
        originalWidth = cameraIntrinsics["width"]
        originalHeight = cameraIntrinsics["height"]
        resizedHeight = max(
            patchSize,
            round(originalHeight * (targetSize / originalWidth) / patchSize)
            * patchSize,
        )
        scaledFocalX = cameraIntrinsics["fx"] * (targetSize / originalWidth)
        scaledFocalY = cameraIntrinsics["fy"] * (resizedHeight / originalHeight)
        finalHeight = targetSize if resizedHeight > targetSize else resizedHeight
        horizontalFieldOfViewDegrees = float(
            np.degrees(2.0 * np.arctan((targetSize / 2.0) / scaledFocalX))
        )
        verticalFieldOfViewDegrees = float(
            np.degrees(2.0 * np.arctan((finalHeight / 2.0) / scaledFocalY))
        )
        return verticalFieldOfViewDegrees, horizontalFieldOfViewDegrees

    @staticmethod
    def _fieldOfViewErrorsDegrees(
        poseEncoding: np.ndarray, cameraIntrinsics: dict[str, float] | None
    ) -> tuple[float | None, float | None]:
        expectedFieldOfView = VggtReconstructionEvaluator._expectedFieldOfViewDegrees(
            cameraIntrinsics
        )
        if expectedFieldOfView is None:
            return None, None
        expectedVerticalDegrees, expectedHorizontalDegrees = expectedFieldOfView
        predictedVerticalDegrees = np.degrees(poseEncoding[:, 7])
        predictedHorizontalDegrees = np.degrees(poseEncoding[:, 8])
        return (
            float(np.mean(np.abs(predictedVerticalDegrees - expectedVerticalDegrees))),
            float(
                np.mean(np.abs(predictedHorizontalDegrees - expectedHorizontalDegrees))
            ),
        )

    @staticmethod
    def _depthConsistencyFractionAndStrip(
        parsedBatch: dict[str, Any],
    ) -> tuple[float | None, dict[str, Any] | None]:
        depthMaps = parsedBatch["depthMaps"]
        if depthMaps is None:
            return None, None
        imageHeight = parsedBatch["imageHeight"]
        imageWidth = parsedBatch["imageWidth"]
        verticalFieldOfView = parsedBatch["poseEncoding"][:, 7]
        horizontalFieldOfView = parsedBatch["poseEncoding"][:, 8]
        focalY = (imageHeight / 2.0) / np.tan(verticalFieldOfView / 2.0)
        focalX = (imageWidth / 2.0) / np.tan(horizontalFieldOfView / 2.0)
        principalX = imageWidth / 2.0
        principalY = imageHeight / 2.0
        pixelX, pixelY = np.meshgrid(
            np.arange(imageWidth, dtype=np.float64),
            np.arange(imageHeight, dtype=np.float64),
        )
        cameraX = (pixelX[None, :, :] - principalX) * depthMaps / focalX[:, None, None]
        cameraY = (pixelY[None, :, :] - principalY) * depthMaps / focalY[:, None, None]
        cameraPoints = np.stack([cameraX, cameraY, depthMaps], axis=-1)
        worldFromDepth = np.empty_like(cameraPoints)
        for frameIndex, cameraToWorld in enumerate(
            parsedBatch["cameraToWorldMatrices"]
        ):
            worldFromDepth[frameIndex] = (
                VggtReconstructionEvaluator._applySimilarityTransform(
                    cameraPoints[frameIndex].reshape(-1, 3), cameraToWorld
                ).reshape(imageHeight, imageWidth, 3)
            )
        perPixelDistance = np.linalg.norm(
            worldFromDepth - parsedBatch["worldPoints"], axis=-1
        )
        validMask = (
            np.isfinite(perPixelDistance) & np.isfinite(depthMaps) & (depthMaps > 0.0)
        )
        batchDiagonal = VggtReconstructionEvaluator._boundingDiagonal(
            parsedBatch["worldPoints"].reshape(-1, 3)[
                np.isfinite(parsedBatch["worldPoints"].reshape(-1, 3)).all(axis=1)
            ]
        )
        if int(validMask.sum()) == 0 or batchDiagonal <= 1e-8:
            consistencyFraction = None
        else:
            consistencyFraction = float(
                np.mean(perPixelDistance[validMask]) / batchDiagonal
            )
        middleFrameIndex = parsedBatch["frameCount"] // 2
        rgbFrame = VggtReconstructionEvaluator._middleRgbFrame(
            parsedBatch["images"], middleFrameIndex
        )
        return consistencyFraction, {
            "rgbFrame": rgbFrame,
            "depthMap": depthMaps[middleFrameIndex],
            "confidenceMap": (
                None
                if parsedBatch["confidenceMap"] is None
                else parsedBatch["confidenceMap"][middleFrameIndex]
            ),
            "errorMap": np.where(
                validMask[middleFrameIndex], perPixelDistance[middleFrameIndex], np.nan
            ),
        }

    @staticmethod
    def _middleRgbFrame(
        images: np.ndarray | None, middleFrameIndex: int
    ) -> np.ndarray | None:
        if images is None or images.ndim != 4 or images.shape[1] != 3:
            return None
        rgbFrame = np.transpose(images[middleFrameIndex], (1, 2, 0)).astype(
            np.float64, copy=False
        )
        if rgbFrame.size > 0 and np.nanmax(rgbFrame) > 1.0:
            rgbFrame = rgbFrame / 255.0
        return np.clip(rgbFrame, 0.0, 1.0)

    @staticmethod
    def _poseAlignmentDisagreementFraction(
        sourceCameraCenters: np.ndarray,
        referenceCameraCenters: np.ndarray | None,
        sourceFrameIndices: list[int],
        referenceFrameIndices: list[int] | None,
        pointSimilarityTransform: np.ndarray,
        referenceDiagonal: float,
    ) -> float | None:
        if referenceCameraCenters is None or referenceFrameIndices is None:
            return None
        if (
            sourceFrameIndices != referenceFrameIndices
            or sourceCameraCenters.shape[0] < 3
        ):
            return None
        pointAlignedCenters = VggtReconstructionEvaluator._applySimilarityTransform(
            sourceCameraCenters, pointSimilarityTransform
        )
        poseSimilarityTransform = (
            VggtReconstructionEvaluator._estimateUmeyamaSimilarityTransform(
                sourceCameraCenters, referenceCameraCenters, lockScaleToOne=False
            )
        )
        poseAlignedCenters = VggtReconstructionEvaluator._applySimilarityTransform(
            sourceCameraCenters, poseSimilarityTransform
        )
        return float(
            np.mean(np.linalg.norm(pointAlignedCenters - poseAlignedCenters, axis=1))
            / referenceDiagonal
        )

    @staticmethod
    def _meanConsecutiveRotationDegrees(
        cameraToWorldMatrices: list[np.ndarray],
    ) -> float | None:
        if len(cameraToWorldMatrices) < 2:
            return None
        rotationDegrees = []
        for frameIndex in range(len(cameraToWorldMatrices) - 1):
            relativeRotation = (
                cameraToWorldMatrices[frameIndex][:3, :3].T
                @ cameraToWorldMatrices[frameIndex + 1][:3, :3]
            )
            cosine = float((np.trace(relativeRotation) - 1.0) / 2.0)
            rotationDegrees.append(
                float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
            )
        return float(np.mean(rotationDegrees))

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
    def _voxelOccupancyIntersectionOverUnion(
        sourcePoints: np.ndarray, referencePoints: np.ndarray, referenceDiagonal: float
    ) -> float | None:
        if (
            referenceDiagonal <= 1e-8
            or sourcePoints.shape[0] == 0
            or referencePoints.shape[0] == 0
        ):
            return None
        voxelSize = (
            referenceDiagonal / VggtReconstructionEvaluator.VOXEL_COUNT_ALONG_DIAGONAL
        )
        origin = referencePoints.min(axis=0) - voxelSize
        sourceKeys = VggtReconstructionEvaluator._packOccupiedVoxels(
            sourcePoints, origin, voxelSize
        )
        referenceKeys = VggtReconstructionEvaluator._packOccupiedVoxels(
            referencePoints, origin, voxelSize
        )
        if sourceKeys.size == 0 and referenceKeys.size == 0:
            return 1.0
        intersectionCount = np.intersect1d(sourceKeys, referenceKeys).size
        unionCount = np.union1d(sourceKeys, referenceKeys).size
        if unionCount == 0:
            return None
        return float(intersectionCount / unionCount)

    @staticmethod
    def _packOccupiedVoxels(
        points: np.ndarray, origin: np.ndarray, voxelSize: float
    ) -> np.ndarray:
        voxelIndices = np.floor((points - origin) / voxelSize).astype(np.int64)
        if voxelIndices.shape[0] == 0:
            return np.zeros((0,), dtype=np.dtype((np.void, 24)))
        uniqueVoxelIndices = np.unique(voxelIndices, axis=0)
        contiguousVoxelIndices = np.ascontiguousarray(
            uniqueVoxelIndices, dtype=np.int64
        )
        packedVoxelKeys = contiguousVoxelIndices.view(
            np.dtype((np.void, contiguousVoxelIndices.dtype.itemsize * 3))
        ).ravel()
        return packedVoxelKeys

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
    def _plotPointSample(
        alignedPoints: np.ndarray,
        residualDistances: np.ndarray,
        randomGenerator: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        if alignedPoints.shape[0] <= VggtReconstructionEvaluator.PLOT_POINT_COUNT:
            return alignedPoints, residualDistances
        chosenIndices = np.sort(
            randomGenerator.choice(
                alignedPoints.shape[0],
                size=VggtReconstructionEvaluator.PLOT_POINT_COUNT,
                replace=False,
            )
        )
        return alignedPoints[chosenIndices], residualDistances[chosenIndices]

    @staticmethod
    def _residualArrowSegments(
        alignedPoints: np.ndarray,
        referencePoints: np.ndarray,
        randomGenerator: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        arrowCount = min(
            VggtReconstructionEvaluator.ARROW_COUNT, alignedPoints.shape[0]
        )
        chosenIndices = np.sort(
            randomGenerator.choice(
                alignedPoints.shape[0], size=arrowCount, replace=False
            )
        )
        arrowStarts = alignedPoints[chosenIndices]
        _distances, neighborIndices = (
            VggtReconstructionEvaluator._nearestNeighborDistancesAndIndices(
                arrowStarts, referencePoints
            )
        )
        return arrowStarts, referencePoints[neighborIndices]

    @staticmethod
    def _mergeMetricRows(
        metricsJsonPath: Path, newMetricRows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        existingMetricRows: list[dict[str, Any]] = []
        if metricsJsonPath.exists():
            existingMetricRows = json.loads(metricsJsonPath.read_text(encoding="utf-8"))
        newKeys = {
            VggtReconstructionEvaluator._metricRowKey(metricRow)
            for metricRow in newMetricRows
        }
        mergedMetricRows = [
            metricRow
            for metricRow in existingMetricRows
            if VggtReconstructionEvaluator._metricRowKey(metricRow) not in newKeys
        ]
        mergedMetricRows.extend(VggtReconstructionEvaluator._jsonReady(newMetricRows))
        mergedMetricRows.sort(
            key=lambda metricRow: (
                (
                    ""
                    if metricRow["overlapFraction"] is None
                    else f"{metricRow['overlapFraction']:.6f}"
                ),
                str(metricRow["sceneId"]),
                int(metricRow["batchIndex"]),
            )
        )
        return mergedMetricRows

    @staticmethod
    def _metricRowKey(metricRow: dict[str, Any]) -> tuple[Any, ...]:
        return (
            metricRow["sceneId"],
            metricRow["frameIndices"],
            metricRow["overlapFraction"],
            metricRow["batchIndex"],
        )

    @staticmethod
    def _writeMetricTable(
        outputDirectory: Path, metricRows: list[dict[str, Any]]
    ) -> None:
        metricsJsonPath = outputDirectory / "metrics.json"
        metricsJsonPath.write_text(
            json.dumps(VggtReconstructionEvaluator._jsonReady(metricRows), indent=2),
            encoding="utf-8",
        )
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
    def _writeFigures(
        figureDirectory: Path,
        metricRows: list[dict[str, Any]],
        plotPayloads: list[dict[str, Any]],
        referenceDescription: str,
    ) -> list[str]:
        figurePaths = [
            VggtReconstructionEvaluator._writeMetricCurveFigures(
                figureDirectory, metricRows
            ),
            VggtReconstructionEvaluator._writeCumulativeDistanceFigure(
                figureDirectory, metricRows
            ),
            VggtReconstructionEvaluator._writeConfidenceScatterFigure(
                figureDirectory, metricRows
            ),
            VggtReconstructionEvaluator._writeCameraTrajectoryFigure(
                figureDirectory, plotPayloads
            ),
            VggtReconstructionEvaluator._writeDepthConsistencyStripFigure(
                figureDirectory, plotPayloads
            ),
            VggtReconstructionEvaluator._writeStaticResidualCloudFigure(
                figureDirectory, plotPayloads
            ),
            VggtReconstructionEvaluator._writeInteractiveResidualFigure(
                figureDirectory, plotPayloads, referenceDescription
            ),
        ]
        if VggtReconstructionEvaluator._rowsHaveGroundTruthScores(metricRows):
            figurePaths.append(
                VggtReconstructionEvaluator._writeMetricCurveFigures(
                    figureDirectory,
                    metricRows,
                    VggtReconstructionEvaluator.GROUND_TRUTH_METRIC_CURVES,
                    "ground_truth_metric_curves",
                    "VGGT ground-truth scores",
                )
            )
        return [str(path) for pathGroup in figurePaths for path in pathGroup]

    @staticmethod
    def _rowsHaveGroundTruthScores(metricRows: list[dict[str, Any]]) -> bool:
        return any(
            metricRow.get("depthAbsoluteRelativeError") is not None
            for metricRow in metricRows
        )

    @staticmethod
    def _seriesIdOfRow(metricRow: dict[str, Any]) -> str:
        return str(metricRow.get("seriesId") or metricRow["sceneId"])

    @staticmethod
    def _rowsForTrendPlots(metricRows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scoredRows = [
            metricRow
            for metricRow in metricRows
            if not metricRow["isReferenceIdentity"]
        ]
        return scoredRows if len(scoredRows) > 0 else list(metricRows)

    @staticmethod
    def _trendHorizontalValues(
        metricRows: list[dict[str, Any]],
    ) -> tuple[str, list[float]]:
        """Return the x-axis label and values: camera baseline, else overlap fraction, else mean frame index."""
        if len(metricRows) > 0 and all(
            metricRow.get("baselineMeters") is not None for metricRow in metricRows
        ):
            return "Camera baseline (m)", [
                float(metricRow["baselineMeters"]) for metricRow in metricRows
            ]
        useOverlapFraction = len(metricRows) > 0 and all(
            metricRow["overlapFraction"] is not None for metricRow in metricRows
        )
        horizontalValues = []
        for metricRow in metricRows:
            if useOverlapFraction:
                horizontalValues.append(float(metricRow["overlapFraction"]))
                continue
            frameIndices = [
                int(frameIndex)
                for frameIndex in str(metricRow["frameIndices"]).split(";")
                if frameIndex != ""
            ]
            horizontalValues.append(
                float(np.mean(frameIndices))
                if len(frameIndices) > 0
                else float(metricRow["batchIndex"])
            )
        horizontalAxisLabel = (
            "Consecutive-frame overlap fraction"
            if useOverlapFraction
            else "Mean sampled frame index"
        )
        return horizontalAxisLabel, horizontalValues

    @staticmethod
    def _writeMetricCurveFigures(
        figureDirectory: Path,
        metricRows: list[dict[str, Any]],
        metricCurves: tuple[tuple[str, str, str], ...] | None = None,
        fileStem: str = "metric_curves",
        figureTitle: str = "VGGT scores",
    ) -> list[Path]:
        """Draw one panel per curve, one line per series, against the trend x axis."""
        metricCurves = metricCurves or VggtReconstructionEvaluator.METRIC_CURVES
        plottedRows = VggtReconstructionEvaluator._rowsForTrendPlots(metricRows)
        horizontalAxisLabel, _horizontalValues = (
            VggtReconstructionEvaluator._trendHorizontalValues(plottedRows)
        )
        sceneIds = list(
            dict.fromkeys(
                VggtReconstructionEvaluator._seriesIdOfRow(metricRow)
                for metricRow in plottedRows
            )
        )
        sceneColors = {
            sceneId: plt.cm.tab10(sceneIndex % 10)
            for sceneIndex, sceneId in enumerate(sceneIds)
        }
        panelRowCount = (len(metricCurves) + 3) // 4
        figure, axes = plt.subplots(
            panelRowCount,
            4,
            figsize=(14.5, 3.6 * panelRowCount),
            constrained_layout=True,
            squeeze=False,
        )
        plotlyFigure = make_subplots(
            rows=panelRowCount,
            cols=4,
            subplot_titles=[curve[1] for curve in metricCurves],
        )
        for curveIndex, (fieldName, curveTitle, verticalAxisLabel) in enumerate(
            metricCurves
        ):
            axis = axes[curveIndex // 4, curveIndex % 4]
            for sceneId in sceneIds:
                sceneRows = [
                    metricRow
                    for metricRow in plottedRows
                    if VggtReconstructionEvaluator._seriesIdOfRow(metricRow) == sceneId
                ]
                _sceneAxisLabel, sceneHorizontalValues = (
                    VggtReconstructionEvaluator._trendHorizontalValues(sceneRows)
                )
                verticalValues = [metricRow.get(fieldName) for metricRow in sceneRows]
                groupedHorizontal = []
                groupedVertical = []
                groupedSpread = []
                groupedKeys = list(
                    dict.fromkeys(
                        round(horizontalValue, 5)
                        for horizontalValue in sceneHorizontalValues
                    )
                )
                for groupedKey in groupedKeys:
                    memberValues = [
                        float(verticalValue)
                        for horizontalValue, verticalValue in zip(
                            sceneHorizontalValues, verticalValues
                        )
                        if verticalValue is not None
                        and np.isfinite(float(verticalValue))
                        and round(horizontalValue, 5) == groupedKey
                    ]
                    if len(memberValues) == 0:
                        continue
                    groupedHorizontal.append(groupedKey)
                    groupedVertical.append(float(np.mean(memberValues)))
                    groupedSpread.append(float(np.std(memberValues)))
                if len(groupedHorizontal) == 0:
                    continue
                axis.errorbar(
                    groupedHorizontal,
                    groupedVertical,
                    yerr=groupedSpread,
                    marker="o",
                    color=sceneColors[sceneId],
                    label=sceneId,
                    capsize=3,
                )
                plotlyRow = curveIndex // 4 + 1
                plotlyColumn = curveIndex % 4 + 1
                plotlyFigure.add_trace(
                    go.Scatter(
                        x=groupedHorizontal,
                        y=groupedVertical,
                        error_y={"type": "data", "array": groupedSpread},
                        mode="lines+markers",
                        name=sceneId,
                        legendgroup=sceneId,
                        showlegend=curveIndex == 0,
                        hovertemplate=f"{sceneId}<br>{horizontalAxisLabel}=%{{x}}<br>{curveTitle}=%{{y}}<extra></extra>",
                    ),
                    row=plotlyRow,
                    col=plotlyColumn,
                )
            axis.set_title(curveTitle)
            axis.set_xlabel(horizontalAxisLabel)
            axis.set_ylabel(verticalAxisLabel)
            if curveIndex == 0 and len(sceneIds) > 1:
                axis.legend(frameon=False)
        figure.suptitle(f"{figureTitle} against {horizontalAxisLabel.lower()}")
        staticPath = figureDirectory / f"{fileStem}.png"
        figure.savefig(staticPath, dpi=140)
        plt.close(figure)
        plotlyFigure.update_layout(
            title=figureTitle, height=360 * panelRowCount, width=1280
        )
        interactivePath = figureDirectory / f"interactive_{fileStem}.html"
        plotlyFigure.write_html(str(interactivePath), include_plotlyjs=True)
        return [staticPath, interactivePath]

    @staticmethod
    def _writeCumulativeDistanceFigure(
        figureDirectory: Path, metricRows: list[dict[str, Any]]
    ) -> list[Path]:
        figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
        for metricRow in metricRows:
            samples = metricRow.get("accuracyDistanceSamples")
            referenceDiagonal = metricRow.get("referenceDiagonal")
            if (
                not samples
                or referenceDiagonal is None
                or float(referenceDiagonal) <= 1e-8
            ):
                continue
            normalizedDistances = np.sort(
                np.asarray(samples, dtype=np.float64) / float(referenceDiagonal)
            )
            fractionOfPoints = np.linspace(
                0.0, 1.0, normalizedDistances.shape[0], endpoint=True
            )
            overlapLabel = (
                "reference identity"
                if metricRow["isReferenceIdentity"]
                else (
                    f"overlap {metricRow['overlapFraction']}"
                    if metricRow["overlapFraction"] is not None
                    else f"batch {metricRow['batchIndex']}"
                )
            )
            axis.plot(
                normalizedDistances,
                fractionOfPoints,
                linestyle="--" if metricRow["isReferenceIdentity"] else "-",
                label=f"{metricRow['sceneId']} {overlapLabel}",
            )
        axis.axvline(
            VggtReconstructionEvaluator.F_SCORE_DIAGONAL_FRACTION,
            color="0.4",
            linewidth=1.0,
            label="F-score threshold",
        )
        axis.set_xlabel("Nearest-neighbor distance / reference diagonal")
        axis.set_ylabel("Fraction of predicted points")
        axis.set_title("Cumulative accuracy after similarity alignment")
        axis.set_xlim(left=0.0)
        axis.legend(frameon=False, fontsize=8)
        staticPath = figureDirectory / "cumulative_nearest_neighbor_distance.png"
        figure.savefig(staticPath, dpi=140)
        plt.close(figure)
        return [staticPath]

    @staticmethod
    def _writeConfidenceScatterFigure(
        figureDirectory: Path, metricRows: list[dict[str, Any]]
    ) -> list[Path]:
        plottedRows = VggtReconstructionEvaluator._rowsForTrendPlots(metricRows)
        figure, axis = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
        for metricRow in plottedRows:
            confidence = metricRow.get("meanWorldPointConfidence")
            accuracy = metricRow.get("filteredMedianAccuracyDistance")
            if confidence is None or accuracy is None:
                continue
            overlapFraction = metricRow.get("overlapFraction")
            axis.scatter(
                confidence,
                accuracy,
                s=46,
                label=(
                    f"batch {metricRow['batchIndex']}"
                    if overlapFraction is None
                    else f"overlap {overlapFraction:g}"
                ),
            )
        axis.set_xlabel("Mean world-point confidence")
        axis.set_ylabel("Median accuracy (reference scene scale)")
        axis.set_title("Confidence against residual size")
        axis.legend(frameon=False, fontsize=8)
        staticPath = figureDirectory / "confidence_versus_accuracy.png"
        figure.savefig(staticPath, dpi=140)
        plt.close(figure)
        return [staticPath]

    @staticmethod
    def _writeCameraTrajectoryFigure(
        figureDirectory: Path, plotPayloads: list[dict[str, Any]]
    ) -> list[Path]:
        figure = plt.figure(figsize=(7.2, 5.4), constrained_layout=True)
        axis = figure.add_subplot(111, projection="3d")
        for payloadIndex, plotPayload in enumerate(plotPayloads):
            cameraCenters = plotPayload["alignedCameraCenters"]
            overlapFraction = plotPayload["overlapFraction"]
            label = (
                f"batch {plotPayload['batchIndex']}"
                if overlapFraction is None
                else f"overlap {overlapFraction:g}"
            )
            axis.plot(
                cameraCenters[:, 0],
                cameraCenters[:, 1],
                cameraCenters[:, 2],
                marker="o",
                label=label,
                color=plt.cm.tab10(payloadIndex % 10),
            )
        axis.set_xlabel("X")
        axis.set_ylabel("Y")
        axis.set_zlabel("Z")
        axis.set_title("Camera centers after the point-cloud similarity alignment")
        axis.legend(frameon=False, fontsize=8)
        staticPath = figureDirectory / "camera_trajectories.png"
        figure.savefig(staticPath, dpi=140)
        plt.close(figure)
        return [staticPath]

    @staticmethod
    def _writeDepthConsistencyStripFigure(
        figureDirectory: Path, plotPayloads: list[dict[str, Any]]
    ) -> list[Path]:
        stripPayloads = [
            plotPayload
            for plotPayload in plotPayloads
            if plotPayload["depthStrip"] is not None
        ][:6]
        if len(stripPayloads) == 0:
            return []
        figure, axes = plt.subplots(
            len(stripPayloads),
            4,
            figsize=(12.5, 2.5 * len(stripPayloads)),
            squeeze=False,
            constrained_layout=True,
        )
        columnTitles = ("RGB", "Depth", "Confidence", "Depth-to-point error")
        for rowIndex, plotPayload in enumerate(stripPayloads):
            depthStrip = plotPayload["depthStrip"]
            VggtReconstructionEvaluator._showRgbPanel(
                axes[rowIndex, 0], depthStrip["rgbFrame"]
            )
            VggtReconstructionEvaluator._showScalarPanel(
                axes[rowIndex, 1], depthStrip["depthMap"], "magma"
            )
            VggtReconstructionEvaluator._showScalarPanel(
                axes[rowIndex, 2], depthStrip["confidenceMap"], "viridis"
            )
            VggtReconstructionEvaluator._showScalarPanel(
                axes[rowIndex, 3], depthStrip["errorMap"], "turbo"
            )
            overlapFraction = plotPayload["overlapFraction"]
            rowLabel = (
                f"batch {plotPayload['batchIndex']}"
                if overlapFraction is None
                else f"overlap {overlapFraction:g}"
            )
            axes[rowIndex, 0].set_ylabel(rowLabel)
            if rowIndex == 0:
                for columnIndex, columnTitle in enumerate(columnTitles):
                    axes[0, columnIndex].set_title(columnTitle)
        figure.suptitle("Middle frame of each batch")
        staticPath = figureDirectory / "depth_consistency_strips.png"
        figure.savefig(staticPath, dpi=140)
        plt.close(figure)
        return [staticPath]

    @staticmethod
    def _showRgbPanel(axis: plt.Axes, rgbFrame: np.ndarray | None) -> None:
        axis.set_xticks([])
        axis.set_yticks([])
        if rgbFrame is None:
            axis.text(0.5, 0.5, "no image", ha="center", va="center")
            return
        axis.imshow(np.clip(rgbFrame, 0.0, 1.0))

    @staticmethod
    def _showScalarPanel(
        axis: plt.Axes, scalarMap: np.ndarray | None, colorMapName: str
    ) -> None:
        axis.set_xticks([])
        axis.set_yticks([])
        if scalarMap is None:
            axis.text(0.5, 0.5, "missing", ha="center", va="center")
            return
        finiteValues = scalarMap[np.isfinite(scalarMap)]
        if finiteValues.size == 0:
            axis.text(0.5, 0.5, "empty", ha="center", va="center")
            return
        lowValue, highValue = np.percentile(finiteValues, [2.0, 98.0])
        if highValue <= lowValue:
            highValue = lowValue + 1e-6
        axis.imshow(scalarMap, cmap=colorMapName, vmin=lowValue, vmax=highValue)

    @staticmethod
    def _writeStaticResidualCloudFigure(
        figureDirectory: Path, plotPayloads: list[dict[str, Any]]
    ) -> list[Path]:
        if len(plotPayloads) == 0:
            return []
        rankedPayloads = sorted(
            plotPayloads,
            key=lambda plotPayload: plotPayload["filteredSymmetricChamferDistance"],
        )
        shownPayloads = [rankedPayloads[0]]
        if len(rankedPayloads) > 1:
            shownPayloads.append(rankedPayloads[-1])
        residualValues = np.concatenate(
            [plotPayload["residualDistances"] for plotPayload in shownPayloads]
        )
        colorLimit = (
            float(np.percentile(residualValues, 95)) if residualValues.size else 1.0
        )
        colorLimit = max(colorLimit, 1e-6)
        figure = plt.figure(
            figsize=(6.2 * len(shownPayloads), 5.2), constrained_layout=True
        )
        for panelIndex, plotPayload in enumerate(shownPayloads):
            axis = figure.add_subplot(
                1, len(shownPayloads), panelIndex + 1, projection="3d"
            )
            pointCoordinates = plotPayload["alignedPointCoordinates"]
            residualDistances = plotPayload["residualDistances"]
            residualImage = axis.scatter(
                pointCoordinates[:, 0],
                pointCoordinates[:, 1],
                pointCoordinates[:, 2],
                c=np.clip(residualDistances, 0.0, colorLimit),
                cmap="viridis",
                s=2,
                vmin=0.0,
                vmax=colorLimit,
            )
            overlapFraction = plotPayload["overlapFraction"]
            panelLabel = (
                f"batch {plotPayload['batchIndex']}"
                if overlapFraction is None
                else f"overlap {overlapFraction:g}"
            )
            axis.set_title(
                f"{panelLabel}\nChamfer {plotPayload['filteredSymmetricChamferDistance']:.4g}"
            )
            axis.set_xlabel("X")
            axis.set_ylabel("Y")
            axis.set_zlabel("Z")
            figure.colorbar(
                residualImage,
                ax=axis,
                fraction=0.046,
                pad=0.08,
                label="nearest-neighbor distance",
            )
        figure.suptitle("Predicted points colored by distance to the reference")
        staticPath = figureDirectory / "residual_point_clouds.png"
        figure.savefig(staticPath, dpi=140)
        plt.close(figure)
        return [staticPath]

    @staticmethod
    def _writeInteractiveResidualFigure(
        figureDirectory: Path,
        plotPayloads: list[dict[str, Any]],
        referenceDescription: str,
    ) -> list[Path]:
        if len(plotPayloads) == 0:
            return []
        residualGroups = [
            plotPayload["residualDistances"]
            for plotPayload in plotPayloads
            if not plotPayload["isReferenceIdentity"]
        ]
        if len(residualGroups) == 0:
            residualGroups = [
                plotPayload["residualDistances"] for plotPayload in plotPayloads
            ]
        residualValues = np.concatenate(residualGroups)
        colorLimit = max(
            float(np.percentile(residualValues, 95)) if residualValues.size else 1.0,
            1e-6,
        )

        def pointTrace(plotPayload: dict[str, Any]) -> go.Scatter3d:
            pointCoordinates = plotPayload["alignedPointCoordinates"]
            return go.Scatter3d(
                x=pointCoordinates[:, 0],
                y=pointCoordinates[:, 1],
                z=pointCoordinates[:, 2],
                mode="markers",
                marker={
                    "size": 2,
                    "color": np.clip(plotPayload["residualDistances"], 0.0, colorLimit),
                    "colorscale": "Viridis",
                    "cmin": 0.0,
                    "cmax": colorLimit,
                    "colorbar": {"title": "nearest-neighbor distance"},
                },
                name="predicted points",
            )

        def arrowTrace(plotPayload: dict[str, Any]) -> go.Scatter3d:
            arrowX, arrowY, arrowZ = [], [], []
            for arrowStart, arrowEnd in zip(
                plotPayload["arrowStarts"], plotPayload["arrowEnds"]
            ):
                arrowX.extend([arrowStart[0], arrowEnd[0], None])
                arrowY.extend([arrowStart[1], arrowEnd[1], None])
                arrowZ.extend([arrowStart[2], arrowEnd[2], None])
            return go.Scatter3d(
                x=arrowX,
                y=arrowY,
                z=arrowZ,
                mode="lines",
                line={"color": "#c2410c", "width": 3},
                name="toward reference",
                hoverinfo="skip",
            )

        frameLabels = []
        frames = []
        for plotPayload in plotPayloads:
            overlapFraction = plotPayload["overlapFraction"]
            frameLabel = f"batch {plotPayload['batchIndex']}"
            if overlapFraction is not None:
                frameLabel = f"{frameLabel} overlap {overlapFraction:g}"
            frameLabels.append(frameLabel)
            frames.append(
                go.Frame(
                    name=frameLabel,
                    data=[pointTrace(plotPayload), arrowTrace(plotPayload)],
                )
            )
        interactiveFigure = go.Figure(data=frames[0].data, frames=frames)
        interactiveFigure.update_layout(
            title=f"Residual clouds. Arrows run from a predicted point toward its nearest reference point. Reference: {referenceDescription}",
            scene={
                "aspectmode": "data",
                "xaxis_title": "X",
                "yaxis_title": "Y",
                "zaxis_title": "Z",
            },
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": 600, "redraw": True},
                                    "fromcurrent": True,
                                },
                            ],
                        }
                    ],
                }
            ],
            sliders=[
                {
                    "active": 0,
                    "steps": [
                        {
                            "label": frameLabel,
                            "method": "animate",
                            "args": [
                                [frameLabel],
                                {
                                    "frame": {"duration": 0, "redraw": True},
                                    "mode": "immediate",
                                },
                            ],
                        }
                        for frameLabel in frameLabels
                    ],
                }
            ],
        )
        interactivePath = figureDirectory / "interactive_residual_clouds.html"
        interactiveFigure.write_html(str(interactivePath), include_plotlyjs=True)
        return [interactivePath]

    @staticmethod
    def _buildResultsSummary(
        metricRows: list[dict[str, Any]],
        referenceDescription: str,
        figurePaths: list[str],
    ) -> str:
        scoredRows = [
            metricRow
            for metricRow in metricRows
            if not metricRow["isReferenceIdentity"]
        ]
        overlapValues = sorted(
            {
                metricRow["overlapFraction"]
                for metricRow in scoredRows
                if metricRow["overlapFraction"] is not None
            }
        )
        lines = [
            "VGGT reconstruction evaluation",
            f"Reference: {referenceDescription}",
            "Point distances are in the reference cloud's units after similarity alignment: meters for metric ground truth, an arbitrary scale for a VGGT stand-in reference.",
            "Symmetric Chamfer is the average of the two directed mean nearest-neighbor distances.",
            f"Filtered scores keep world points at or above the {VggtReconstructionEvaluator.CONFIDENCE_KEEP_PERCENTILE:g}th percentile of world_points_conf.",
            f"F-score counts points within {VggtReconstructionEvaluator.F_SCORE_DIAGONAL_FRACTION:.1%} of the reference diagonal.",
            f"Voxel overlap uses cells that are 1/{VggtReconstructionEvaluator.VOXEL_COUNT_ALONG_DIAGONAL} of that diagonal.",
            "Field-of-view error compares pose_enc with camera_intrinsics.json after VGGT's 518-wide resize and crop.",
            "Depth consistency divides the mean depth-to-world-point gap by that batch's own diagonal.",
            "Mean consecutive rotation is camera motion inside the batch, not an error.",
            "",
            f"Rows in metrics.csv: {len(metricRows)} ({sum(1 for metricRow in metricRows if metricRow['isReferenceIdentity'])} reference-identity checks)",
            f"Distinct overlap fractions on scored rows: {len(overlapValues) if overlapValues else 0}",
            "",
            f"{'batch':>5} {'overlap':>8} {'chamfer':>10} {'fscore':>8} {'voxel':>8} {'fovH':>8} {'depth':>8} {'forward':>8} {'rot':>8}",
        ]
        for metricRow in metricRows:
            lines.append(
                f"{metricRow['batchIndex']:5d} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['overlapFraction']):>8} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['filteredSymmetricChamferDistance']):>10} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['filteredFScore']):>8} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['voxelOccupancyIntersectionOverUnion']):>8} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['meanAbsoluteHorizontalFieldOfViewErrorDegrees']):>8} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['meanDepthConsistencyFractionOfDiagonal']):>8} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['forwardSeconds']):>8} "
                f"{VggtReconstructionEvaluator._summaryNumber(metricRow['meanConsecutiveRotationDegrees']):>8}"
            )
        groundTruthRows = [
            metricRow
            for metricRow in metricRows
            if metricRow.get("depthAbsoluteRelativeError") is not None
        ]
        if groundTruthRows:
            lines.extend(
                [
                    "",
                    "Pixel-matched ground-truth scores (per output: Open3D RANSAC on same-pixel pairs, then Umeyama refits on the best 80%; ground-truth units; medRel uses median depth scaling only)",
                    f"{'batch':>5} {'depthRel':>9} {'medRel':>9} {'delta1':>8} {'dcErr':>9} {'pmErr':>9} {'camErr':>9} {'rotDeg':>8} {'shRel':>9} {'shErr':>9}",
                ]
            )
            for metricRow in groundTruthRows:
                lines.append(
                    f"{metricRow['batchIndex']:5d} "
                    + " ".join(
                        f"{VggtReconstructionEvaluator._summaryNumber(metricRow[fieldName]):>{columnWidth}}"
                        for fieldName, columnWidth in zip(
                            VggtReconstructionEvaluator.GROUND_TRUTH_METRIC_FIELD_NAMES,
                            (9, 9, 8, 9, 9, 9, 8, 9, 9),
                        )
                    )
                )
        lines.extend(["", "Observations"])
        lines.extend(
            VggtReconstructionEvaluator._observationLines(scoredRows, overlapValues)
        )
        lines.extend(["", "Figures"])
        lines.extend(figurePaths)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _observationLines(
        scoredRows: list[dict[str, Any]], overlapValues: list[float]
    ) -> list[str]:
        observations = []
        filteredChamfer = [
            metricRow["filteredSymmetricChamferDistance"]
            for metricRow in scoredRows
            if metricRow["filteredSymmetricChamferDistance"] is not None
        ]
        unfilteredChamfer = [
            metricRow["unfilteredPredictionSymmetricChamferDistance"]
            for metricRow in scoredRows
            if metricRow["unfilteredPredictionSymmetricChamferDistance"] is not None
            and metricRow["filteredSymmetricChamferDistance"] not in (None, 0)
        ]
        pairedRatios = []
        for metricRow in scoredRows:
            filteredValue = metricRow["filteredSymmetricChamferDistance"]
            unfilteredValue = metricRow["unfilteredPredictionSymmetricChamferDistance"]
            if (
                filteredValue is None
                or unfilteredValue is None
                or filteredValue <= 1e-8
            ):
                continue
            pairedRatios.append(unfilteredValue / filteredValue)
        if pairedRatios and float(np.median(pairedRatios)) > 2.0:
            observations.append(
                "Unfiltered Chamfer is more than twice the confidence-filtered Chamfer. "
                "Low-confidence points account for a large share of the raw residual. Compare overlap with the filtered scores."
            )
        forwardSeconds = [
            float(metricRow["forwardSeconds"])
            for metricRow in scoredRows
            if metricRow["forwardSeconds"] is not None
        ]
        if len(forwardSeconds) >= 2 and float(np.mean(forwardSeconds)) > 0.0:
            coefficientOfVariation = float(
                np.std(forwardSeconds) / np.mean(forwardSeconds)
            )
            if coefficientOfVariation < 0.15:
                observations.append(
                    "Forward-pass time varies by less than 15% across scored batches. "
                    "With batch size and resolution fixed, that time is a cost figure and is not evidence about overlap."
                )
        horizontalFieldOfViewErrors = [
            float(metricRow["meanAbsoluteHorizontalFieldOfViewErrorDegrees"])
            for metricRow in scoredRows
            if metricRow["meanAbsoluteHorizontalFieldOfViewErrorDegrees"] is not None
        ]
        if (
            horizontalFieldOfViewErrors
            and float(np.mean(horizontalFieldOfViewErrors)) > 5.0
        ):
            observations.append(
                f"Mean horizontal field-of-view error is {float(np.mean(horizontalFieldOfViewErrors)):.2f} degrees "
                "against the dataset intrinsics. This comparison does not use the similarity alignment."
            )
        if len(overlapValues) < 3:
            observations.append(
                f"Scored rows cover {len(overlapValues)} distinct overlap fraction(s). "
                "A correlation against overlap needs several settings. Set OVERLAP_FRACTION for each clip and run again. "
                "Matching rows are replaced, and the metric curves are redrawn from the accumulated table."
            )
        else:
            observations.extend(
                VggtReconstructionEvaluator._overlapCorrelationLines(scoredRows)
            )
        poseRows = [
            metricRow
            for metricRow in scoredRows
            if metricRow["poseAlignmentDisagreementFractionOfDiagonal"] is not None
        ]
        if len(poseRows) == 0:
            observations.append(
                "Pose-head versus point-head disagreement is filled in only when a scored batch uses the same frame indices as the reference reconstruction."
            )
        else:
            meanDisagreement = float(
                np.mean(
                    [
                        metricRow["poseAlignmentDisagreementFractionOfDiagonal"]
                        for metricRow in poseRows
                    ]
                )
            )
            observations.append(
                f"On matching frame indices, the point-cloud similarity and the camera-center similarity differ by {meanDisagreement:.3f} of the reference diagonal. "
                "A large fraction means the pose head and the point head do not agree on one alignment."
            )
        if (
            len(observations) == 0
            and len(filteredChamfer) == 0
            and len(unfilteredChamfer) == 0
        ):
            observations.append(
                "No scored batch was available beyond the reference-identity check."
            )
        return observations

    @staticmethod
    def _overlapCorrelationLines(scoredRows: list[dict[str, Any]]) -> list[str]:
        correlationLines = []
        chamferCorrelation = VggtReconstructionEvaluator._pearsonCorrelation(
            [metricRow["overlapFraction"] for metricRow in scoredRows],
            [metricRow["filteredSymmetricChamferDistance"] for metricRow in scoredRows],
        )
        if chamferCorrelation is not None:
            if chamferCorrelation <= -0.3:
                correlationLines.append(
                    f"Filtered Chamfer falls as overlap increases (Pearson r = {chamferCorrelation:.2f} across batches). "
                    "The confidence-filtered points sit closer to the reference when consecutive frames share more of the scene."
                )
            elif chamferCorrelation >= 0.3:
                correlationLines.append(
                    f"Filtered Chamfer rises as overlap increases (Pearson r = {chamferCorrelation:.2f} across batches). "
                    "Check the residual clouds for a short-baseline depth failure or a reference that covers a different extent than the prediction."
                )
            else:
                correlationLines.append(
                    f"Filtered Chamfer has a weak linear association with overlap (Pearson r = {chamferCorrelation:.2f}). "
                    "Use the residual clouds to see whether the remaining error is outliers, missing coverage, or a surface shift."
                )
        forwardCorrelation = VggtReconstructionEvaluator._pearsonCorrelation(
            [metricRow["overlapFraction"] for metricRow in scoredRows],
            [metricRow["forwardSeconds"] for metricRow in scoredRows],
        )
        if forwardCorrelation is not None and abs(forwardCorrelation) < 0.3:
            correlationLines.append(
                f"Forward-pass time does not track overlap (Pearson r = {forwardCorrelation:.2f}). "
                "Quality changes on the geometry panels are separate from compute."
            )
        return correlationLines

    @staticmethod
    def _pearsonCorrelation(xValues: list[Any], yValues: list[Any]) -> float | None:
        pairedX = []
        pairedY = []
        for xValue, yValue in zip(xValues, yValues):
            if xValue is None or yValue is None:
                continue
            xNumber = float(xValue)
            yNumber = float(yValue)
            if np.isfinite(xNumber) and np.isfinite(yNumber):
                pairedX.append(xNumber)
                pairedY.append(yNumber)
        if len(pairedX) < 3:
            return None
        xArray = np.asarray(pairedX, dtype=np.float64)
        yArray = np.asarray(pairedY, dtype=np.float64)
        if float(np.std(xArray)) < 1e-12 or float(np.std(yArray)) < 1e-12:
            return None
        return float(np.corrcoef(xArray, yArray)[0, 1])

    @staticmethod
    def _summaryNumber(value: Any) -> str:
        if value is None:
            return "—"
        number = float(value)
        if not np.isfinite(number):
            return "—"
        return f"{number:.4g}"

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
    def _jsonReady(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: VggtReconstructionEvaluator._jsonReady(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [VggtReconstructionEvaluator._jsonReady(item) for item in value]
        if isinstance(value, (np.floating, float)):
            number = float(value)
            return number if np.isfinite(number) else None
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        return value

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
