"""Similarity (scale + rotation + translation) alignment of point clouds with scaled ICP, plus Chamfer comparison metrics."""

from __future__ import annotations

import itertools

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


class PointCloudAlignmentAndChamferComparator:
    """Align a source point cloud onto a fixed reference cloud without point correspondences, then score how well they agree."""

    @staticmethod
    def estimateSimilarityTransformFromPairedPoints(
        sourcePoints: np.ndarray, referencePoints: np.ndarray, withScaling: bool = True
    ) -> np.ndarray:
        """Open3D's Umeyama fit from paired source points to reference points, without reflection."""
        sourcePoints = np.asarray(sourcePoints, dtype=np.float64)
        referencePoints = np.asarray(referencePoints, dtype=np.float64)
        if (
            sourcePoints.ndim != 2 or sourcePoints.shape[1] != 3
            or len(sourcePoints) < 3 or sourcePoints.shape != referencePoints.shape
        ):
            raise ValueError(f"Need >= 3 paired points with equal shapes, got {sourcePoints.shape} and {referencePoints.shape}")
        if not np.isfinite(sourcePoints).all() or not np.isfinite(referencePoints).all():
            raise ValueError("Paired points must be finite")
        if withScaling and np.sum(np.var(sourcePoints, axis=0)) < 1e-12:
            raise ValueError("Source points have no spread, so the scale is undefined.")
        pointIndices = np.arange(len(sourcePoints), dtype=np.int32)
        return np.asarray(
            o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=withScaling).compute_transformation(
                o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sourcePoints)),
                o3d.geometry.PointCloud(o3d.utility.Vector3dVector(referencePoints)),
                o3d.utility.Vector2iVector(np.column_stack((pointIndices, pointIndices))),
            )
        )

    @staticmethod
    def solveUmeyamaSimilarityTransformFromPairedPoints(sourcePoints: np.ndarray, referencePoints: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return Open3D's paired fit as (scale, rotation, translation) for the scaled-ICP callers."""
        transform = PointCloudAlignmentAndChamferComparator.estimateSimilarityTransformFromPairedPoints(sourcePoints, referencePoints)
        scale = float(np.linalg.norm(transform[:3, 0]))
        return scale, transform[:3, :3] / scale, transform[:3, 3]

    @staticmethod
    def refineSimilarityTransformWithScaledIcp(
        sourcePoints: np.ndarray,
        referencePoints: np.ndarray,
        initialSimilarityTransform: tuple[float, np.ndarray, np.ndarray],
        maximumIterationCount: int = 50,
        inlierDistanceToMedianRatio: float = 2.5,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Scaled ICP: pair nearest neighbours in both directions, drop far pairs, re-solve Umeyama on all pairs; repeat until stable.

        Pairs run source -> nearest reference and reference -> nearest source. With one-direction pairs the scale keeps
        shrinking (source points past the reference's edge are always pulled inward); the reverse pairs counteract that.
        Pairs farther than inlierDistanceToMedianRatio x their direction's median distance count as outliers or non-overlap.
        Returns the (scale, rotationMatrix, translationVector) that maps the original sourcePoints onto referencePoints.
        """
        referenceKdTree = cKDTree(referencePoints)
        scale, rotationMatrix, translationVector = initialSimilarityTransform
        previousMeanInlierDistance = np.inf
        for _ in range(maximumIterationCount):
            transformedSourcePoints = scale * sourcePoints @ rotationMatrix.T + translationVector
            sourceToReferenceDistances, nearestReferenceIndices = referenceKdTree.query(transformedSourcePoints)
            referenceToSourceDistances, nearestSourceIndices = cKDTree(transformedSourcePoints).query(referencePoints)
            sourceInlierMask = sourceToReferenceDistances <= inlierDistanceToMedianRatio * np.median(sourceToReferenceDistances)
            referenceInlierMask = referenceToSourceDistances <= inlierDistanceToMedianRatio * np.median(referenceToSourceDistances)
            meanInlierDistance = float(sourceToReferenceDistances[sourceInlierMask].mean() + referenceToSourceDistances[referenceInlierMask].mean()) / 2.0
            if previousMeanInlierDistance - meanInlierDistance <= 1e-6 * meanInlierDistance:
                break
            previousMeanInlierDistance = meanInlierDistance
            scale, rotationMatrix, translationVector = PointCloudAlignmentAndChamferComparator.solveUmeyamaSimilarityTransformFromPairedPoints(
                np.vstack((sourcePoints[sourceInlierMask], sourcePoints[nearestSourceIndices[referenceInlierMask]])),
                np.vstack((referencePoints[nearestReferenceIndices[sourceInlierMask]], referencePoints[referenceInlierMask])),
            )
        return scale, rotationMatrix, translationVector

    @staticmethod
    def _refineCoarseSimilarityTransformAndMeasureFit(
        coarseSourcePoints: np.ndarray,
        coarseReferencePoints: np.ndarray,
        coarseReferenceKdTree: cKDTree,
        initialSimilarityTransform: tuple[float, np.ndarray, np.ndarray],
    ) -> tuple[tuple[float, np.ndarray, np.ndarray], float]:
        """Short scaled ICP on the subsamples; returns the transform and its symmetric median nearest-neighbour distance (lower = better fit)."""
        scale, rotationMatrix, translationVector = PointCloudAlignmentAndChamferComparator.refineSimilarityTransformWithScaledIcp(
            coarseSourcePoints, coarseReferencePoints, initialSimilarityTransform, maximumIterationCount=15
        )
        transformedCoarseSourcePoints = scale * coarseSourcePoints @ rotationMatrix.T + translationVector
        symmetricMedianDistance = float(
            np.median(coarseReferenceKdTree.query(transformedCoarseSourcePoints)[0]) + np.median(cKDTree(transformedCoarseSourcePoints).query(coarseReferencePoints)[0])
        )
        return (scale, rotationMatrix, translationVector), symmetricMedianDistance

    @staticmethod
    def alignSourcePointCloudToReferenceWithSvd(
        sourcePointCloud: o3d.geometry.PointCloud,
        referencePointCloud: o3d.geometry.PointCloud,
        maximumSampledPointCount: int = 20000,
        coarseSampledPointCount: int = 1000,
    ) -> o3d.geometry.PointCloud:
        """Return a copy of sourcePointCloud moved onto the fixed referencePointCloud by the best similarity transform.

        The clouds may have different point counts and no known correspondences. ICP only finds the nearest good fit, so the
        start matters: both clouds are centred, the source is scaled to the reference's RMS spread, and a short scaled ICP on
        small subsamples runs from the identity rotation and from every rotation mapping the source principal axes onto the
        reference principal axes. The best fit (lowest symmetric median nearest-neighbour distance) is then turned by
        +-30 degrees about 13 axes to escape nearby wrong fits, and the winner is refined by a full scaled ICP. Neither input
        is mutated; colors are kept. With partial overlap the scale is only as well pinned as the shared 3D structure: if
        the overlap is mostly a few large cropped planes, the scale can come out a few percent too small.
        """
        sourcePoints, referencePoints = np.asarray(sourcePointCloud.points, dtype=np.float64), np.asarray(referencePointCloud.points, dtype=np.float64)
        if len(sourcePoints) < 3 or len(referencePoints) < 3 or not (np.isfinite(sourcePoints).all() and np.isfinite(referencePoints).all()):
            raise ValueError("Both point clouds need at least 3 points, all finite.")
        randomGenerator = np.random.default_rng(0)
        sampledSourcePoints = sourcePoints[randomGenerator.permutation(len(sourcePoints))[:maximumSampledPointCount]]
        sampledReferencePoints = referencePoints[randomGenerator.permutation(len(referencePoints))[:maximumSampledPointCount]]
        coarseSourcePoints, coarseReferencePoints = sampledSourcePoints[:coarseSampledPointCount], sampledReferencePoints[:coarseSampledPointCount]
        coarseReferenceKdTree = cKDTree(coarseReferencePoints)

        # 1. Initial guesses: match centroids and RMS spread, and try the identity plus every principal-axis rotation.
        sourceCentroid, referenceCentroid = sampledSourcePoints.mean(axis=0), sampledReferencePoints.mean(axis=0)
        centeredSourcePoints, centeredReferencePoints = sampledSourcePoints - sourceCentroid, sampledReferencePoints - referenceCentroid
        initialScale = float(np.sqrt(np.mean(np.sum(centeredReferencePoints**2, axis=1)) / max(np.mean(np.sum(centeredSourcePoints**2, axis=1)), 1e-12)))
        sourcePrincipalAxes = np.linalg.eigh(centeredSourcePoints.T @ centeredSourcePoints)[1]
        referencePrincipalAxes = np.linalg.eigh(centeredReferencePoints.T @ centeredReferencePoints)[1]
        candidateRotationMatrices = [np.eye(3)]
        for axisOrder in itertools.permutations(range(3)):
            for axisSigns in itertools.product((-1.0, 1.0), repeat=3):
                principalAxisRotation = referencePrincipalAxes @ np.diag(axisSigns)[list(axisOrder)] @ sourcePrincipalAxes.T
                if np.linalg.det(principalAxisRotation) > 0:  # keep proper rotations, drop mirror images
                    candidateRotationMatrices.append(principalAxisRotation)

        # 2. Coarse search: short scaled ICP on the subsamples from each guess; keep the best fit.
        bestCoarseTransform, bestSymmetricMedianDistance = min(
            (
                PointCloudAlignmentAndChamferComparator._refineCoarseSimilarityTransformAndMeasureFit(
                    coarseSourcePoints, coarseReferencePoints, coarseReferenceKdTree,
                    (initialScale, candidateRotationMatrix, referenceCentroid - initialScale * candidateRotationMatrix @ sourceCentroid),
                )
                for candidateRotationMatrix in candidateRotationMatrices
            ),
            key=lambda transformAndDistance: transformAndDistance[1],
        )

        # 3. Local search: principal axes of partly overlapping clouds can disagree by tens of degrees, beyond ICP's reach, so
        #    turn the best rotation by +-30 degrees about the 13 symmetry axes of a cube and keep a better fit (up to 3 rounds).
        #    The 26 non-zero vectors with entries in {-1, 0, 1} come in +- pairs; "axis > (0, 0, 0)" keeps the one starting positive.
        cubeSymmetryAxes = [np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis) for axis in itertools.product((-1, 0, 1), repeat=3) if axis > (0, 0, 0)]
        turnRotationMatrices = [o3d.geometry.get_rotation_matrix_from_axis_angle(np.radians(turnDegrees) * axis) for axis in cubeSymmetryAxes for turnDegrees in (-30.0, 30.0)]
        coarseSourceCentroid = coarseSourcePoints.mean(axis=0)
        for _ in range(3):
            scale, rotationMatrix, translationVector = bestCoarseTransform
            mappedSourceCentroid = scale * rotationMatrix @ coarseSourceCentroid + translationVector
            turnedTransform, turnedSymmetricMedianDistance = min(
                (
                    PointCloudAlignmentAndChamferComparator._refineCoarseSimilarityTransformAndMeasureFit(
                        coarseSourcePoints, coarseReferencePoints, coarseReferenceKdTree,
                        (scale, turnRotationMatrix @ rotationMatrix, mappedSourceCentroid - scale * turnRotationMatrix @ rotationMatrix @ coarseSourceCentroid),
                    )
                    for turnRotationMatrix in turnRotationMatrices
                ),
                key=lambda transformAndDistance: transformAndDistance[1],
            )
            if turnedSymmetricMedianDistance >= bestSymmetricMedianDistance:
                break
            bestCoarseTransform, bestSymmetricMedianDistance = turnedTransform, turnedSymmetricMedianDistance

        # 4. Refine the best guess with all sampled points, then apply it to a copy of the full source cloud.
        scale, rotationMatrix, translationVector = PointCloudAlignmentAndChamferComparator.refineSimilarityTransformWithScaledIcp(
            sampledSourcePoints, sampledReferencePoints, bestCoarseTransform
        )
        similarityTransformMatrix = np.eye(4)
        similarityTransformMatrix[:3, :3], similarityTransformMatrix[:3, 3] = scale * rotationMatrix, translationVector
        return o3d.geometry.PointCloud(sourcePointCloud).transform(similarityTransformMatrix)

    @staticmethod
    def computeAccuracyCompletenessAndChamferMetrics(alignedSourcePointCloud: o3d.geometry.PointCloud, referencePointCloud: o3d.geometry.PointCloud) -> dict[str, float]:
        """Nearest-neighbour distance metrics between two already-aligned clouds, in their shared units (the reference's units).

        accuracyMean / accuracyMedian: source point -> nearest reference point (high = spurious or misplaced source points).
        completenessMean / completenessMedian: reference point -> nearest source point (high = parts of the reference missing).
        chamferDistance: (accuracyMean + completenessMean) / 2.
        """
        if not alignedSourcePointCloud.has_points() or not referencePointCloud.has_points():
            raise ValueError("Both point clouds must contain points.")
        accuracyDistances = np.asarray(alignedSourcePointCloud.compute_point_cloud_distance(referencePointCloud))
        completenessDistances = np.asarray(referencePointCloud.compute_point_cloud_distance(alignedSourcePointCloud))
        return {
            "accuracyMean": float(accuracyDistances.mean()),
            "accuracyMedian": float(np.median(accuracyDistances)),
            "completenessMean": float(completenessDistances.mean()),
            "completenessMedian": float(np.median(completenessDistances)),
            "chamferDistance": float((accuracyDistances.mean() + completenessDistances.mean()) / 2.0),
        }

    @staticmethod
    def computeChamferDistanceBetweenPointClouds(firstAlignedPointCloud: o3d.geometry.PointCloud, secondAlignedPointCloud: o3d.geometry.PointCloud) -> float:
        """Symmetric Chamfer distance: mean of the first->second and second->first mean nearest-neighbour distances, in the clouds' units."""
        return PointCloudAlignmentAndChamferComparator.computeAccuracyCompletenessAndChamferMetrics(firstAlignedPointCloud, secondAlignedPointCloud)["chamferDistance"]
