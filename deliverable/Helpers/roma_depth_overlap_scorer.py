"""Depth/pose overlap using RoMa's published ground-truth warp implementation.

This uses RoMa's geometry utilities, NOT its learned RGB matcher. No checkpoint
is needed. Missing depth is unknown evidence, rather than evidence of no overlap.
See Docs/overlap_method.md for the denominator and camera conventions.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as torchFunctional

from Vendor.RoMa.geometry import get_gt_warp


class RomaDepthOverlapScorer:
    """Measure sampled image-area overlap, in both directions, on a CPU grid."""

    def __init__(self, pixelSampleStride=4, relativeDepthErrorThreshold=0.05,
                 minValidDepthFraction=0.3, minAssessableFraction=0.8):
        if not isinstance(pixelSampleStride, int) or pixelSampleStride < 1:
            raise ValueError("pixelSampleStride must be a positive integer.")
        if not 0 < relativeDepthErrorThreshold < 1:
            raise ValueError("relativeDepthErrorThreshold must be in (0, 1).")
        if not 0 <= minValidDepthFraction <= 1 or not 0 <= minAssessableFraction <= 1:
            raise ValueError("Coverage thresholds must be in [0, 1].")
        self.parameters = dict(pixelSampleStride=pixelSampleStride,
                               relativeDepthErrorThreshold=relativeDepthErrorThreshold,
                               minValidDepthFraction=minValidDepthFraction,
                               minAssessableFraction=minAssessableFraction)

    def prepareFrameGeometry(self, depthMeters, intrinsicsMatrix, cameraToWorldMatrix):
        """Sanitize depth and rescale K for exact strided pixel samples.

        Call once for each loaded frame; pass the returned object explicitly to
        scoreFramePair. Integer pixel centers are the public API convention.
        Affine Bonn calibration matrices are intentionally inverted in full;
        transposing their upper-left block would give an incorrect inverse.
        """
        depthArray = np.asarray(depthMeters, dtype=np.float64)
        intrinsicsArray = np.array(intrinsicsMatrix, dtype=np.float64, copy=True)
        cameraToWorldArray = np.asarray(cameraToWorldMatrix, dtype=np.float64)
        if depthArray.ndim != 2 or min(depthArray.shape) < 2:
            raise ValueError("depthMeters must be a 2D image with both dimensions >= 2.")
        if (intrinsicsArray.shape != (3, 3) or not np.isfinite(intrinsicsArray).all()
                or not np.allclose(intrinsicsArray[2], [0, 0, 1])
                or intrinsicsArray[0, 0] <= 0 or intrinsicsArray[1, 1] <= 0
                or abs(np.linalg.det(intrinsicsArray)) < 1e-12):
            raise ValueError("A finite, invertible pinhole intrinsics matrix is required.")
        if (cameraToWorldArray.shape != (4, 4) or not np.isfinite(cameraToWorldArray).all()
                or not np.allclose(cameraToWorldArray[3], [0, 0, 0, 1])
                or abs(np.linalg.det(cameraToWorldArray[:3, :3])) < 1e-12):
            raise ValueError("A finite, invertible camera-to-world matrix is required.")
        pixelSampleStride = self.parameters["pixelSampleStride"]
        sampledDepth = depthArray[::pixelSampleStride, ::pixelSampleStride].copy()
        if min(sampledDepth.shape) < 2:
            raise ValueError("Sampling stride leaves fewer than two rows or columns.")
        sampledDepth[~np.isfinite(sampledDepth) | (sampledDepth <= 0)] = 0
        intrinsicsArray[:2] /= pixelSampleStride
        # RoMa uses half-integer pixel centers with align_corners=False. The
        # principal-point shift is a coordinate change, not a calibration edit.
        romaIntrinsics = intrinsicsArray.copy()
        romaIntrinsics[0, 2] += 0.5
        romaIntrinsics[1, 2] += 0.5
        imageHeight, imageWidth = sampledDepth.shape
        pixelY, pixelX = np.mgrid[:imageHeight, :imageWidth]
        pixelRays = np.linalg.inv(intrinsicsArray) @ np.stack(
            [pixelX.ravel(), pixelY.ravel(), np.ones(sampledDepth.size)])
        return {
            "depth": torch.from_numpy(sampledDepth)[None],
            "romaIntrinsics": torch.from_numpy(romaIntrinsics)[None],
            "cameraToWorld": cameraToWorldArray.copy(),
            "cameraPoints": torch.from_numpy(pixelRays * sampledDepth.ravel()),
            "parameters": self.parameters.copy(),
        }

    @torch.no_grad()
    def scoreFramePair(self, firstFrameGeometry, secondFrameGeometry):
        """Return symmetric overlap plus auditable directional counts.

        overlap=None means insufficient evidence. An overlap of zero is a valid
        measurement of no shared visible surface. These must remain distinct.
        """
        for frameGeometry in (firstFrameGeometry, secondFrameGeometry):
            if frameGeometry["parameters"] != self.parameters:
                raise ValueError("Frame preparation and scorer parameters differ.")
        forwardResult = self.scoreDirectionalOverlap(firstFrameGeometry, secondFrameGeometry)
        reverseResult = self.scoreDirectionalOverlap(secondFrameGeometry, firstFrameGeometry)
        pairReliable = forwardResult["reliable"] and reverseResult["reliable"]
        return {"overlap": min(forwardResult["overlap"], reverseResult["overlap"])
                if pairReliable else None, "reliable": pairReliable,
                "firstToSecond": forwardResult, "secondToFirst": reverseResult}

    @torch.no_grad()
    def scoreDirectionalOverlap(self, sourceGeometry, targetGeometry):
        """Fraction of assessable, valid source pixels shared with the target.

        A projected surface behind/outside the target is known non-shared. A
        target depth hole, invalid projection, or RoMa's excluded border is
        unknown. Valid target depth permits RoMa's relative-depth test to decide
        shared vs non-shared, including occlusions and inconsistent surfaces.
        """
        sourceDepth, targetDepth = sourceGeometry["depth"], targetGeometry["depth"]
        relativeTransform = np.linalg.inv(targetGeometry["cameraToWorld"]) @ sourceGeometry["cameraToWorld"]
        transformTensor = torch.from_numpy(relativeTransform)[None]
        warpGrid, sharedProbability = get_gt_warp(
            sourceDepth, targetDepth, transformTensor,
            sourceGeometry["romaIntrinsics"], targetGeometry["romaIntrinsics"],
            depth_interpolation_mode="nearest",
            relative_depth_error_threshold=self.parameters["relativeDepthErrorThreshold"])
        validSource = sourceDepth > 0
        # RoMa's mask alone conflates missing target depth with disjoint views.
        # Its returned grid and transformed z let us distinguish those cases.
        targetHeight, targetWidth = targetDepth.shape[1:]
        projectedX = (warpGrid[..., 0] + 1) * targetWidth / 2
        projectedY = (warpGrid[..., 1] + 1) * targetHeight / 2
        transformedDepth = (transformTensor[0, 2, :3] @ sourceGeometry["cameraPoints"]
                            + transformTensor[0, 2, 3]).reshape_as(sourceDepth)
        finiteProjection = torch.isfinite(warpGrid).all(dim=-1) & torch.isfinite(transformedDepth)
        positiveDepth = transformedDepth > 0
        insideImage = ((projectedX >= 0) & (projectedX < targetWidth)
                       & (projectedY >= 0) & (projectedY < targetHeight))
        insideRomaBounds = ((projectedX > 0) & (projectedX < targetWidth - 1)
                            & (projectedY > 0) & (projectedY < targetHeight - 1))
        sampledTargetDepth = torchFunctional.grid_sample(
            targetDepth[:, None], torch.nan_to_num(warpGrid, nan=2., posinf=2., neginf=-2.),
            mode="nearest", align_corners=False)[:, 0]
        knownOutside = torch.isfinite(transformedDepth) & (~positiveDepth | (finiteProjection & ~insideImage))
        hasTargetEvidence = finiteProjection & positiveDepth & insideRomaBounds & (sampledTargetDepth > 0)
        assessableMask = validSource & (knownOutside | hasTargetEvidence)
        sharedMask = assessableMask & positiveDepth & (sharedProbability > 0)
        validCount = int(validSource.sum())
        assessableCount = int(assessableMask.sum())
        sharedCount = int(sharedMask.sum())
        validDepthFraction = validCount / sourceDepth.numel()
        assessableFraction = assessableCount / validCount if validCount else 0.
        rejectionReasons = []
        if not assessableCount:
            rejectionReasons.append("no_assessable_source_pixels")
        if validDepthFraction < self.parameters["minValidDepthFraction"]:
            rejectionReasons.append("insufficient_valid_source_depth")
        if assessableFraction < self.parameters["minAssessableFraction"]:
            rejectionReasons.append("insufficient_assessable_source_depth")
        return {"overlap": sharedCount / assessableCount if not rejectionReasons else None,
                "reliable": not rejectionReasons, "rejectionReasons": rejectionReasons,
                "sampleCount": sourceDepth.numel(), "validSourceCount": validCount,
                "sharedCount": sharedCount, "nonSharedCount": assessableCount - sharedCount,
                "unknownCount": validCount - assessableCount,
                "validDepthFraction": validDepthFraction, "assessableFraction": assessableFraction}
