"""Corresponding-pixel scores for the fixed frame-00 target of each anchor."""

from __future__ import annotations

import numpy as np
from vggt.utils.geometry import unproject_depth_map_to_point_map

from Helpers.vggt_reconstruction_evaluator import VggtReconstructionEvaluator


class VggtAnchorReconstructionEvaluator:
    PROTOCOL_VERSION = "anchor_pixel_correspondence_v1"
    ALIGNMENT_SETTINGS = {
        "seed": VggtReconstructionEvaluator.RANDOM_SEED,
        "ransacPairCount": VggtReconstructionEvaluator.PIXEL_MATCHED_RANSAC_PAIR_COUNT,
        "ransacDiagonalFraction": VggtReconstructionEvaluator.PIXEL_MATCHED_RANSAC_INLIER_DIAGONAL_FRACTION,
        "refitCount": VggtReconstructionEvaluator.PIXEL_MATCHED_ALIGNMENT_REFIT_COUNT,
        "keepFraction": VggtReconstructionEvaluator.PIXEL_MATCHED_ALIGNMENT_KEEP_FRACTION,
    }

    @staticmethod
    def scoreAnchorPrediction(prediction: dict, target: dict) -> list[dict]:
        height, width = target["height"], target["width"]
        if prediction["depth"].shape != (height, width) or prediction["world_points"].shape != (height, width, 3):
            raise ValueError("Prediction and anchor pixel grids must match exactly")
        depthPoints = unproject_depth_map_to_point_map(
            prediction["depth"][None, ..., None], prediction["world_to_camera"][None], prediction["intrinsics"][None]
        )[0]
        columns, rows = target["pixels"].T
        scores = []
        for outputName, pointMap in (("depth_camera", depthPoints), ("point_head", prediction["world_points"])):
            source = pointMap[rows, columns].astype(np.float64)
            valid = np.isfinite(source).all(axis=1)
            if outputName == "depth_camera":
                valid &= np.isfinite(prediction["depth"][rows, columns]) & (prediction["depth"][rows, columns] > 0)
            shared = target["sharedPoints"]
            row = {
                "output": outputName, "status": "ok" if valid.all() else "partial_predictions",
                "targetPointCount": len(source), "finitePointCount": int(valid.sum()), "coverage": float(valid.mean()),
                "sharedTargetPointCount": int(shared.sum()),
                "sharedCoverage": float(valid[shared].mean()) if shared.any() else None,
                "pointMeanErrorCm": None, "pointMedianErrorCm": None, "pointP90ErrorCm": None,
                "finitePointMeanErrorCm": None, "sharedPointMeanErrorCm": None,
                "sharedPointMedianErrorCm": None, "sharedPointP90ErrorCm": None,
                "depthAbsoluteRelativeError": None, "depthDeltaBelow125": None,
                "sharedDepthAbsoluteRelativeError": None, "sharedDepthDeltaBelow125": None,
                "alignmentTransform": None, "alignmentScale": None,
            }
            try:
                if int(valid.sum()) < 4:
                    raise ValueError("Too few finite correspondences for robust anchor alignment")
                # Reuse the existing seeded RANSAC + five 80%-trimmed Open3D fits.
                transform = VggtReconstructionEvaluator._estimatePixelMatchedSimilarityTransform(source[valid], target["points"][valid])
                scale = float(np.linalg.norm(transform[:3, 0]))
                if not np.isfinite(transform).all() or scale <= 0:
                    raise ValueError("Alignment did not produce a finite positive similarity")
                errors = np.full(len(source), np.nan)
                errors[valid] = 100 * np.linalg.norm(source[valid] @ transform[:3, :3].T + transform[:3, 3] - target["points"][valid], axis=1)
                row.update(alignmentTransform=transform.tolist(), alignmentScale=scale, finitePointMeanErrorCm=float(errors[valid].mean()))
                # Primary errors require full target coverage; partial errors are diagnostic only.
                if valid.all():
                    row.update(pointMeanErrorCm=float(errors.mean()), pointMedianErrorCm=float(np.median(errors)), pointP90ErrorCm=float(np.percentile(errors, 90)))
                if shared.any() and valid[shared].all():
                    row.update(sharedPointMeanErrorCm=float(errors[shared].mean()), sharedPointMedianErrorCm=float(np.median(errors[shared])), sharedPointP90ErrorCm=float(np.percentile(errors[shared], 90)))
                if outputName == "depth_camera":
                    ratios = scale * prediction["depth"][rows, columns] / target["depth"]
                    for selection, prefix in ((np.ones(len(source), dtype=bool), ""), (shared, "shared")):
                        if selection.any() and valid[selection].all():
                            absoluteRelative = float(np.abs(ratios[selection] - 1).mean())
                            delta = float((np.maximum(ratios[selection], 1 / ratios[selection]) < 1.25).mean())
                            if prefix:
                                row.update(sharedDepthAbsoluteRelativeError=absoluteRelative, sharedDepthDeltaBelow125=delta)
                            else:
                                row.update(depthAbsoluteRelativeError=absoluteRelative, depthDeltaBelow125=delta)
            except (ValueError, RuntimeError) as error:
                row.update(status="alignment_failed", error=str(error))
            scores.append(row)
        return scores
