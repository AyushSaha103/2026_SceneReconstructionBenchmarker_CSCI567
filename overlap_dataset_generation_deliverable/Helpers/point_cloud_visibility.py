"""Visibility of known world-space points from one calibrated depth image.

This is a reference-geometry test: a point must project onto a valid measured
surface at matching optical z. Frustum membership alone cannot establish
visibility. All input coordinates follow the normalized integer-pixel contract.
"""

import numpy as np


class PointCloudVisibility:
    OUTSIDE = 0
    UNKNOWN_DEPTH = 1
    OCCLUDED = 2
    DEPTH_DISAGREEMENT = 3
    VISIBLE = 4
    INVALID_POINT = 5
    CLASS_NAMES = ("outside", "unknownDepth", "occluded", "depthDisagreement", "visible", "invalidPoint")

    def __init__(self, absoluteToleranceMeters=0.02, relativeTolerance=0.01):
        if (not np.isfinite(absoluteToleranceMeters) or absoluteToleranceMeters < 0
                or not np.isfinite(relativeTolerance) or not 0 <= relativeTolerance < 1):
            raise ValueError("Visibility tolerances must be finite and nonnegative; relativeTolerance < 1.")
        self.parameters = {"absoluteToleranceMeters": float(absoluteToleranceMeters),
                           "relativeTolerance": float(relativeTolerance)}

    @staticmethod
    def prepareFrame(frameRecord, depthMeters):
        """Validate calibration once, keeping an explicit depth array/memory map."""
        depth = np.asarray(depthMeters)
        intrinsics = np.asarray(frameRecord["intrinsicsMatrix"], dtype=np.float64)
        worldToCamera = np.asarray(frameRecord["worldToCameraMatrix"], dtype=np.float64)
        if depth.shape != (frameRecord["height"], frameRecord["width"]):
            raise ValueError("Depth dimensions disagree with frame calibration.")
        if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
                or not np.allclose(intrinsics[2], [0, 0, 1])
                or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
            raise ValueError("Expected finite pinhole intrinsics.")
        if (worldToCamera.shape != (4, 4) or not np.isfinite(worldToCamera).all()
                or not np.allclose(worldToCamera[3], [0, 0, 0, 1])
                or abs(np.linalg.det(worldToCamera[:3, :3])) < 1e-12):
            raise ValueError("Expected an invertible finite world-to-camera matrix.")
        return {"depth": depth, "intrinsics": intrinsics, "worldToCamera": worldToCamera,
                "width": frameRecord["width"], "height": frameRecord["height"]}

    def classifyWorldPoints(self, worldPoints, frameGeometry):
        """Classify an N x 3 point block and return source-aligned pixel indices.

        Image pixels occupy [-0.5, width-0.5) in integer-center coordinates.
        Nearest sampling uses floor(coordinate+0.5), with a documented tie rule.
        Nonfinite/missing depth is unknown; no neighborhood filling is performed.
        A point farther than the surface is occluded; one significantly nearer
        disagrees with the reference depth and is also excluded from visibility.
        """
        points = np.asarray(worldPoints, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("worldPoints must have shape N x 3.")
        count = len(points)
        classes = np.full(count, self.OUTSIDE, dtype=np.uint8)
        pixelIndices = np.full(count, -1, dtype=np.int64)
        finite = np.isfinite(points).all(axis=1)
        classes[~finite] = self.INVALID_POINT
        validIndices = np.flatnonzero(finite)
        transform = frameGeometry["worldToCamera"]
        cameraPoints = points[finite] @ transform[:3, :3].T + transform[:3, 3]
        inFront = np.isfinite(cameraPoints).all(axis=1) & (cameraPoints[:, 2] > 0)
        validIndices, cameraPoints = validIndices[inFront], cameraPoints[inFront]
        projected = cameraPoints @ frameGeometry["intrinsics"].T
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            imagePoints = projected[:, :2]/projected[:, [2]]
        inImage = (np.isfinite(imagePoints).all(axis=1)
                   & (imagePoints[:, 0] >= -.5) & (imagePoints[:, 0] < frameGeometry["width"]-.5)
                   & (imagePoints[:, 1] >= -.5) & (imagePoints[:, 1] < frameGeometry["height"]-.5))
        validIndices, cameraPoints, imagePoints = validIndices[inImage], cameraPoints[inImage], imagePoints[inImage]
        pixels = np.floor(imagePoints+.5).astype(np.int64)
        flatPixels = pixels[:, 1]*frameGeometry["width"] + pixels[:, 0]
        pixelIndices[validIndices] = flatPixels
        referenceDepth = frameGeometry["depth"].reshape(-1)[flatPixels]
        knownDepth = np.isfinite(referenceDepth) & (referenceDepth > 0)
        classes[validIndices] = self.UNKNOWN_DEPTH
        knownIndices = validIndices[knownDepth]
        referenceDepth = referenceDepth[knownDepth]
        error = cameraPoints[knownDepth, 2] - referenceDepth
        tolerance = np.maximum(self.parameters["absoluteToleranceMeters"],
                               self.parameters["relativeTolerance"]*referenceDepth)
        classes[knownIndices] = self.VISIBLE
        classes[knownIndices[error > tolerance]] = self.OCCLUDED
        classes[knownIndices[error < -tolerance]] = self.DEPTH_DISAGREEMENT
        return {"classification": classes, "pixelIndices": pixelIndices,
                "visibleMask": classes == self.VISIBLE,
                "counts": np.bincount(classes, minlength=len(self.CLASS_NAMES))}

    def determineViewablePoints(self, worldPoints, frameRecord, depthMeters):
        """Public single-image function returning a point-aligned visibility mask."""
        return self.classifyWorldPoints(worldPoints, self.prepareFrame(frameRecord, depthMeters))
