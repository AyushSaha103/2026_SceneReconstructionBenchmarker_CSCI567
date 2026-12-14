"""Camera poses and depth-grounded visibility/parallax; no simulator dependency."""

from __future__ import annotations

import numpy as np


class CameraParallaxGeometry:
    # Habitat camera: right/up/back. Exported CV camera: right/down/forward.
    habitatFromCv = np.diag([1.0, -1.0, -1.0, 1.0])

    @staticmethod
    def buildIntrinsics(width, height, horizontalFovDegrees):
        if min(width, height) < 2 or not 0 < horizontalFovDegrees < 180:
            raise ValueError("Require positive dimensions and FOV in (0, 180).")
        focalLength = width / (2 * np.tan(np.deg2rad(horizontalFovDegrees) / 2))
        # Integer coordinates refer to pixel centers, from 0 through width-1.
        return np.array([[focalLength, 0, (width - 1) / 2],
                         [0, focalLength, (height - 1) / 2], [0, 0, 1]], dtype=float)

    @staticmethod
    def buildCameraPoses(anchorPosition, yawDegrees, pitchDegrees, baselineMeters,
                         yawSweepDegrees=10.0, imageCount=10):
        if imageCount != 10:
            raise ValueError("This experiment uses exactly ten images per condition.")
        if not np.isfinite([*anchorPosition, yawDegrees, pitchDegrees, baselineMeters, yawSweepDegrees]).all() or baselineMeters < 0:
            raise ValueError("Require finite camera parameters and a nonnegative baseline.")
        anchorPosition = np.asarray(anchorPosition, dtype=float)
        yaw = np.deg2rad(yawDegrees)
        rightDirection = np.array([np.cos(yaw), 0, -np.sin(yaw)])
        poses = []
        for fraction in np.linspace(0.0, 1.0, imageCount):
            angle = np.deg2rad(yawDegrees + fraction * yawSweepDegrees)
            pitch = np.deg2rad(pitchDegrees)
            yawRotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                                    [-np.sin(angle), 0, np.cos(angle)]])
            pitchRotation = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)],
                                      [0, np.sin(pitch), np.cos(pitch)]])
            cameraToWorld = np.eye(4)
            cameraToWorld[:3, :3] = yawRotation @ pitchRotation
            cameraToWorld[:3, 3] = anchorPosition + fraction * baselineMeters * rightDirection
            poses.append(cameraToWorld)
        return np.asarray(poses)

    @staticmethod
    def unprojectDepth(depth, intrinsics, cameraToWorldCv, pixelStride=1):
        rows, columns = np.mgrid[0:depth.shape[0]:pixelStride, 0:depth.shape[1]:pixelStride]
        depthValues = depth[::pixelStride, ::pixelStride].reshape(-1)
        rays = np.column_stack((columns.ravel(), rows.ravel(), np.ones(columns.size))) @ np.linalg.inv(intrinsics).T
        cameraPoints = rays * depthValues[:, None]
        worldPoints = cameraPoints @ cameraToWorldCv[:3, :3].T + cameraToWorldCv[:3, 3]
        return worldPoints, np.isfinite(depthValues) & (depthValues > 0)

    @classmethod
    def measureReferenceVisibility(cls, referenceDepth, targetDepth, intrinsics,
                                   referencePoseCv, targetPoseCv, pixelStride=4,
                                   depthAbsoluteTolerance=0.03, depthRelativeTolerance=0.01):
        worldPoints, validReference = cls.unprojectDepth(referenceDepth, intrinsics, referencePoseCv, pixelStride)
        targetPoints = (worldPoints - targetPoseCv[:3, 3]) @ targetPoseCv[:3, :3]
        positiveDepth = targetPoints[:, 2] > 0
        projected = targetPoints @ intrinsics.T
        pixels = projected[:, :2] / np.where(positiveDepth, targetPoints[:, 2], 1)[:, None]
        height, width = targetDepth.shape
        finitePixels = np.isfinite(pixels).all(axis=1)
        # Roundoff can send an exactly-on-border pixel a few ulps outside.
        pixelBoundaryTolerance = 1e-6
        inBounds = (finitePixels & positiveDepth & validReference
                    & (pixels[:, 0] >= -pixelBoundaryTolerance) & (pixels[:, 0] <= width - 1 + pixelBoundaryTolerance)
                    & (pixels[:, 1] >= -pixelBoundaryTolerance) & (pixels[:, 1] <= height - 1 + pixelBoundaryTolerance))
        safePixels = np.where(inBounds[:, None], pixels, 0)
        columns, rows = np.rint(safePixels).astype(int).T
        sampledDepth = targetDepth[rows, columns]
        visible = (inBounds & np.isfinite(sampledDepth) & (sampledDepth > 0)
                   & (np.abs(sampledDepth - targetPoints[:, 2])
                      <= depthAbsoluteTolerance + depthRelativeTolerance * targetPoints[:, 2]))
        # Angle between two rays TO THE SAME GT POINT removes rotational optical flow.
        referenceRays = worldPoints[visible] - referencePoseCv[:3, 3]
        targetRays = worldPoints[visible] - targetPoseCv[:3, 3]
        crossNorm = np.linalg.norm(np.cross(referenceRays, targetRays), axis=1)
        dotProduct = np.einsum("ij,ij->i", referenceRays, targetRays)
        angles = np.rad2deg(np.arctan2(crossNorm, dotProduct))
        referenceCount = int(validReference.sum())
        return visible.reshape(referenceDepth[::pixelStride, ::pixelStride].shape), {
            "validReferenceSampleCount": referenceCount, "visibleReferenceSampleCount": int(visible.sum()),
            "referenceVisibleFraction": float(visible.sum() / referenceCount) if referenceCount else None,
            "triangulationAngleDegreesMedian": float(np.median(angles)) if len(angles) else None,
            "triangulationAngleDegreesP90": float(np.percentile(angles, 90)) if len(angles) else None,
        }
