"""Estimate retained keyframe image area from verified feature correspondences."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class FrameAreaOverlapEstimator:
    """Stateful consecutive-frame tracking with an explicit, resettable keyframe.

    Inputs are equally sized uint8 BGR images. Homographies map keyframe pixels
    to candidate pixels. A reliable fit is still only a planar approximation;
    the returned fraction does not establish 3D visibility or detect occlusion.
    """

    def __init__(
        self,
        flowMethod: str = "pyrlk",
        xFeatureMatcher: Any = None,
        maxFeatureCount: int = 1200,
        minMatchCount: int = 12,
        minInlierRatio: float = 0.6,
        minInlierAreaFraction: float = 0.04,
        ransacThresholdPixels: float = 2.5,
        maxMedianReprojectionErrorPixels: float = 2.0,
        forwardBackwardThresholdPixels: float = 1.5,
        gridSampleStride: int = 4,
    ) -> None:
        if flowMethod not in ("pyrlk", "xfeat"):
            raise ValueError("flowMethod must be 'pyrlk' or 'xfeat'.")
        if flowMethod == "xfeat" and xFeatureMatcher is None:
            raise ValueError("Pass an XFeat matcher loaded once at startup.")
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (maxFeatureCount, minMatchCount, gridSampleStride)):
            raise ValueError("Feature counts and grid stride must be integers.")
        if not 4 <= minMatchCount <= maxFeatureCount or gridSampleStride < 1:
            raise ValueError("Require 4 <= minMatchCount <= maxFeatureCount and a positive grid stride.")
        if not 0 < minInlierRatio <= 1 or not 0 < minInlierAreaFraction <= 1:
            raise ValueError("Inlier ratio and area thresholds must be in (0, 1].")
        if not all(np.isfinite(value) and value > 0 for value in (
            ransacThresholdPixels, maxMedianReprojectionErrorPixels, forwardBackwardThresholdPixels,
        )):
            raise ValueError("Pixel error thresholds must be finite and positive.")
        self.parameters = {
            "flowMethod": flowMethod, "maxFeatureCount": maxFeatureCount,
            "minMatchCount": minMatchCount, "minInlierRatio": minInlierRatio,
            "minInlierAreaFraction": minInlierAreaFraction,
            "ransacThresholdPixels": ransacThresholdPixels,
            "maxMedianReprojectionErrorPixels": maxMedianReprojectionErrorPixels,
            "forwardBackwardThresholdPixels": forwardBackwardThresholdPixels,
            "gridSampleStride": gridSampleStride,
        }
        self.xFeatureMatcher = xFeatureMatcher
        self.keyframeBgrFrame: np.ndarray | None = None
        self.previousGrayFrame: np.ndarray | None = None
        self.keyframeFeaturePoints = np.empty((0, 2), dtype=np.float32)
        self.previousFeaturePoints = np.empty((0, 2), dtype=np.float32)

    def resetKeyframe(self, keyframeBgrFrame: np.ndarray) -> None:
        """Detect fresh PyrLK features and forget tracks from the old keyframe."""
        if keyframeBgrFrame.dtype != np.uint8 or keyframeBgrFrame.ndim != 3 or keyframeBgrFrame.shape[2] != 3:
            raise ValueError("Expected a uint8 BGR frame with shape (height, width, 3).")
        self.keyframeBgrFrame = keyframeBgrFrame.copy()
        self.previousGrayFrame = cv2.cvtColor(keyframeBgrFrame, cv2.COLOR_BGR2GRAY)
        self.keyframeFeaturePoints = np.empty((0, 2), dtype=np.float32)
        if self.parameters["flowMethod"] == "pyrlk":
            featurePoints = cv2.goodFeaturesToTrack(
                self.previousGrayFrame, maxCorners=self.parameters["maxFeatureCount"],
                qualityLevel=0.01, minDistance=8, blockSize=7,
            )
            if featurePoints is not None:
                self.keyframeFeaturePoints = featurePoints.reshape(-1, 2)
        self.previousFeaturePoints = self.keyframeFeaturePoints.copy()

    def estimateCandidateOverlap(self, candidateBgrFrame: np.ndarray) -> dict[str, Any]:
        """Advance one source frame and estimate its overlap with the keyframe.

        PyrLK callers must supply every consecutive source frame, including
        frames that will not be selected. XFeat directly matches the two views.
        """
        if self.keyframeBgrFrame is None:
            raise RuntimeError("Call resetKeyframe before estimating overlap.")
        if candidateBgrFrame.shape != self.keyframeBgrFrame.shape or candidateBgrFrame.dtype != np.uint8:
            raise ValueError("Candidate and keyframe must have identical uint8 BGR dimensions.")
        if self.parameters["flowMethod"] == "xfeat":
            keyframePoints, candidatePoints = self.xFeatureMatcher.match_xfeat(
                cv2.cvtColor(self.keyframeBgrFrame, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(candidateBgrFrame, cv2.COLOR_BGR2RGB),
                top_k=self.parameters["maxFeatureCount"],
            )
        else:
            candidateGrayFrame = cv2.cvtColor(candidateBgrFrame, cv2.COLOR_BGR2GRAY)
            candidatePoints = np.empty((0, 2), dtype=np.float32)
            validTrackMask = np.zeros(len(self.previousFeaturePoints), dtype=bool)
            if len(self.previousFeaturePoints):
                trackedPoints, forwardStatus, _ = cv2.calcOpticalFlowPyrLK(
                    self.previousGrayFrame, candidateGrayFrame, self.previousFeaturePoints.reshape(-1, 1, 2),
                    None, winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                )
                if trackedPoints is not None:
                    # Failed forward tracks must not seed a backward optical-flow call.
                    forwardMask = forwardStatus.ravel().astype(bool) & np.isfinite(trackedPoints).all(axis=(1, 2))
                    forwardIndices = np.flatnonzero(forwardMask)
                    if len(forwardIndices):
                        backwardPoints, backwardStatus, _ = cv2.calcOpticalFlowPyrLK(
                            candidateGrayFrame, self.previousGrayFrame, trackedPoints[forwardMask],
                            None, winSize=(21, 21), maxLevel=3,
                        )
                        if backwardPoints is not None:
                            backwardErrors = np.linalg.norm(
                                backwardPoints.reshape(-1, 2) - self.previousFeaturePoints[forwardMask], axis=1,
                            )
                            validTrackMask[forwardIndices] = (
                                backwardStatus.ravel().astype(bool)
                                & np.isfinite(backwardErrors)
                                & (backwardErrors <= self.parameters["forwardBackwardThresholdPixels"])
                            )
                    candidatePoints = trackedPoints.reshape(-1, 2)[validTrackMask]
            self.keyframeFeaturePoints = self.keyframeFeaturePoints[validTrackMask]
            self.previousFeaturePoints = candidatePoints
            self.previousGrayFrame = candidateGrayFrame
            keyframePoints = self.keyframeFeaturePoints
        frameHeight, frameWidth = candidateBgrFrame.shape[:2]
        return self.estimateOverlapFromCorrespondences(keyframePoints, candidatePoints, frameWidth, frameHeight)

    def estimateOverlapFromCorrespondences(
        self, keyframePoints: np.ndarray, candidatePoints: np.ndarray, frameWidth: int, frameHeight: int,
    ) -> dict[str, Any]:
        """Fit RANSAC from original keyframe coordinates; reject weak fits."""
        keyframePoints = np.asarray(keyframePoints, dtype=np.float32).reshape(-1, 2)
        candidatePoints = np.asarray(candidatePoints, dtype=np.float32).reshape(-1, 2)
        if keyframePoints.shape != candidatePoints.shape:
            raise ValueError("Correspondence arrays must have matching shapes.")
        validMatchMask = np.isfinite(keyframePoints).all(axis=1) & np.isfinite(candidatePoints).all(axis=1)
        for matchedPoints in (keyframePoints, candidatePoints):
            validMatchMask &= (
                (matchedPoints[:, 0] >= 0) & (matchedPoints[:, 0] < frameWidth)
                & (matchedPoints[:, 1] >= 0) & (matchedPoints[:, 1] < frameHeight)
            )
        keyframePoints, candidatePoints = keyframePoints[validMatchMask], candidatePoints[validMatchMask]
        overlapEstimate = {
            "overlapFraction": None, "status": "insufficientMatches", "matchCount": len(keyframePoints),
            "inlierCount": 0, "inlierRatio": 0.0, "medianReprojectionErrorPixels": None,
            "referenceInlierAreaFraction": 0.0, "candidateInlierAreaFraction": 0.0, "homography": None,
        }
        if len(keyframePoints) < self.parameters["minMatchCount"]:
            return overlapEstimate
        try:
            homography, inlierMask = cv2.findHomography(
                keyframePoints, candidatePoints, cv2.RANSAC, self.parameters["ransacThresholdPixels"],
            )
        except cv2.error:
            homography, inlierMask = None, None
        overlapEstimate["status"] = "invalidHomography"
        if homography is None or inlierMask is None:
            return overlapEstimate
        inlierMask = inlierMask.ravel().astype(bool)
        overlapEstimate["inlierCount"] = int(inlierMask.sum())
        overlapEstimate["inlierRatio"] = float(inlierMask.mean())
        if inlierMask.sum() < self.parameters["minMatchCount"] or inlierMask.mean() < self.parameters["minInlierRatio"]:
            overlapEstimate["status"] = "insufficientInliers"
            return overlapEstimate
        for fieldName, matchedPoints in (
            ("referenceInlierAreaFraction", keyframePoints), ("candidateInlierAreaFraction", candidatePoints),
        ):
            # Hull area is only a fit-support diagnostic, never the overlap score.
            overlapEstimate[fieldName] = float(
                cv2.contourArea(cv2.convexHull(matchedPoints[inlierMask])) / (frameWidth * frameHeight)
            )
        if min(overlapEstimate["referenceInlierAreaFraction"], overlapEstimate["candidateInlierAreaFraction"]) < self.parameters["minInlierAreaFraction"]:
            overlapEstimate["status"] = "insufficientSpatialSupport"
            return overlapEstimate
        try:
            overlapFraction = self.estimateFrameOverlapFromHomography(
                homography, frameWidth, frameHeight, self.parameters["gridSampleStride"],
            )
        except ValueError:
            return overlapEstimate
        projectedPoints = cv2.perspectiveTransform(keyframePoints[inlierMask, None], homography).reshape(-1, 2)
        medianError = float(np.median(np.linalg.norm(projectedPoints - candidatePoints[inlierMask], axis=1)))
        overlapEstimate["medianReprojectionErrorPixels"] = medianError
        if not np.isfinite(medianError) or medianError > self.parameters["maxMedianReprojectionErrorPixels"]:
            overlapEstimate["status"] = "highReprojectionError"
            return overlapEstimate
        overlapEstimate.update(status="reliable", overlapFraction=overlapFraction, homography=homography.tolist())
        return overlapEstimate

    @staticmethod
    def estimateFrameOverlapFromHomography(
        homography: np.ndarray, frameWidth: int, frameHeight: int, gridSampleStride: int = 4,
    ) -> float:
        """Measure directional retained reference area using equal-area grid cells.

        Cell centers span [0, width) x [0, height). Grid dimensions are rounded
        up, so every cell has equal area even when stride does not divide size.
        Invalid or horizon-crossing mappings raise ValueError, never score zero.
        """
        homography = np.asarray(homography, dtype=np.float64)
        if frameWidth < 1 or frameHeight < 1 or gridSampleStride < 1:
            raise ValueError("Image dimensions and grid stride must be positive.")
        if homography.shape != (3, 3) or not np.isfinite(homography).all():
            raise ValueError("Expected a finite 3x3 homography.")
        homographyScale = float(np.max(np.abs(homography)))
        if homographyScale == 0:
            raise ValueError("A zero matrix is not a homography.")
        homography = homography / homographyScale
        if abs(homography[2, 2]) < 1e-12 or np.linalg.matrix_rank(homography) < 3:
            raise ValueError("Singular homography or horizon at the reference origin.")
        homography = homography / homography[2, 2]
        imageCorners = np.array([[0, 0, 1], [frameWidth, 0, 1], [frameWidth, frameHeight, 1], [0, frameHeight, 1]], dtype=np.float64)
        mappedCorners = imageCorners @ homography.T
        if np.any(mappedCorners[:, 2] <= 1e-8):
            raise ValueError("The projective horizon intersects the image.")
        mappedPolygon = (mappedCorners[:, :2] / mappedCorners[:, 2:]).astype(np.float32)
        if not np.isfinite(mappedPolygon).all() or not cv2.isContourConvex(mappedPolygon) or cv2.contourArea(mappedPolygon, oriented=True) <= 1e-6:
            raise ValueError("The homography folds, reflects, or collapses the reference image.")
        gridColumns = int(np.ceil(frameWidth / gridSampleStride))
        gridRows = int(np.ceil(frameHeight / gridSampleStride))
        columnGrid, rowGrid = np.meshgrid(
            (np.arange(gridColumns) + 0.5) * frameWidth / gridColumns,
            (np.arange(gridRows) + 0.5) * frameHeight / gridRows,
        )
        referenceGrid = np.column_stack((columnGrid.ravel(), rowGrid.ravel(), np.ones(columnGrid.size)))
        mappedGrid = referenceGrid @ homography.T
        mappedCoordinates = mappedGrid[:, :2] / mappedGrid[:, 2:]
        return float(np.mean(
            (mappedCoordinates[:, 0] >= 0) & (mappedCoordinates[:, 0] < frameWidth)
            & (mappedCoordinates[:, 1] >= 0) & (mappedCoordinates[:, 1] < frameHeight)
        ))
