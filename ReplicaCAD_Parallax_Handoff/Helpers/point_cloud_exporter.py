"""Colored binary PLY exports and pixel/frame provenance, without Open3D."""

from pathlib import Path

import numpy as np

from .camera_parallax_geometry import CameraParallaxGeometry as Geometry


class PointCloudExporter:
    vertexDtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                            ("red", "u1"), ("green", "u1"), ("blue", "u1")])

    @classmethod
    def writeColoredPly(cls, filePath, points, colors):
        points, colors = np.asarray(points), np.asarray(colors)
        if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Points and colors must both have shape (N, 3).")
        if not np.isfinite(points).all() or colors.dtype != np.uint8:
            raise ValueError("Require finite XYZ coordinates and uint8 RGB colors.")
        vertices = np.empty(len(points), dtype=cls.vertexDtype)
        for index, name in enumerate(("x", "y", "z")):
            vertices[name] = points[:, index]
        for index, name in enumerate(("red", "green", "blue")):
            vertices[name] = colors[:, index]
        header = ("ply\nformat binary_little_endian 1.0\n"
                  "comment Ground-truth sampled visible surfaces; world coordinates in meters\n"
                  f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        with Path(filePath).open("wb") as output:
            output.write(header.encode("ascii"))
            output.write(vertices.tobytes())

    @classmethod
    def exportFrameCloud(cls, rgb, depth, intrinsics, cameraToWorldCv, pixelStride, plyPath):
        points, valid = Geometry.unprojectDepth(depth, intrinsics, cameraToWorldCv, pixelStride)
        colors = rgb[::pixelStride, ::pixelStride].reshape(-1, 3)[valid]
        rows, columns = np.mgrid[0:depth.shape[0]:pixelStride, 0:depth.shape[1]:pixelStride]
        pixelCoordinates = np.column_stack((columns.ravel(), rows.ravel()))[valid].astype(np.uint16)
        points = points[valid].astype(np.float32)
        cls.writeColoredPly(plyPath, points, colors)
        return points, colors, pixelCoordinates

    @staticmethod
    def saveCloudPreview(points, colors, cameraToWorldCv, cameraPosesCv, outputPath, title, axisBounds=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plot in reference-camera coordinates: right, forward, up.
        cameraPoints = (points - cameraToWorldCv[:3, 3]) @ cameraToWorldCv[:3, :3]
        plotPoints = cameraPoints[:, [0, 2, 1]] * [1, 1, -1]
        indices = np.linspace(0, len(points) - 1, min(18000, len(points)), dtype=int)
        figure = plt.figure(figsize=(7, 5.4), layout="constrained")
        axes = figure.add_subplot(111, projection="3d")
        axes.scatter(*plotPoints[indices].T, c=colors[indices] / 255, s=0.5, depthshade=False, rasterized=True)
        cameraCenters = (cameraPosesCv[:, :3, 3] - cameraToWorldCv[:3, 3]) @ cameraToWorldCv[:3, :3]
        cameraCenters = cameraCenters[:, [0, 2, 1]] * [1, 1, -1]
        axes.plot(*cameraCenters.T, color="#c43d3d", marker="o", markersize=2, linewidth=1, label="Cameras")
        if axisBounds is None:
            axisBounds = np.array([np.percentile(plotPoints, 1, axis=0), np.percentile(plotPoints, 99, axis=0)])
            axisBounds[0] = np.minimum(axisBounds[0], cameraCenters.min(axis=0) - .3)
            axisBounds[1] = np.maximum(axisBounds[1], cameraCenters.max(axis=0) + .3)
        axes.set_xlim(*axisBounds[:, 0]); axes.set_ylim(*axisBounds[:, 1]); axes.set_zlim(*axisBounds[:, 2])
        axes.set_box_aspect(np.maximum(axisBounds[1] - axisBounds[0], .1))
        axes.view_init(elev=23, azim=-62)
        axes.set_xlabel("Right (m)"); axes.set_ylabel("Forward (m)"); axes.set_zlabel("Up (m)")
        axes.set_title(title + f"\n{len(points):,} GT points; subsampled display", fontsize=11)
        axes.legend(loc="upper right", fontsize=8)
        figure.savefig(outputPath, dpi=130)
        plt.close(figure)
        return axisBounds
