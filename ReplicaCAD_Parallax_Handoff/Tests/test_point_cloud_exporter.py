"""Verify metric XYZ, color/pixel correspondence, and portable PLY encoding."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from Helpers.point_cloud_exporter import PointCloudExporter


class PointCloudExporterTests(unittest.TestCase):
    def testDepthUnprojectionAndPlyRoundTrip(self):
        depth = np.full((4, 4), 2, dtype=np.float32)
        depth[0, 0] = 0
        rgb = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        intrinsics = np.array([[2., 0, 1.5], [0, 2., 1.5], [0, 0, 1.]])
        pose = np.eye(4); pose[:3, 3] = [2, 3, 4]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            points, colors, pixels = PointCloudExporter.exportFrameCloud(rgb, depth, intrinsics, pose, 2, path)
            np.testing.assert_array_equal(pixels, [[2, 0], [0, 2], [2, 2]])
            np.testing.assert_allclose(points, [[2.5, 1.5, 6], [.5, 3.5, 6], [2.5, 3.5, 6]])
            np.testing.assert_array_equal(colors, rgb[pixels[:, 1], pixels[:, 0]])
            with path.open("rb") as source:
                header = b""
                while not header.endswith(b"end_header\n"):
                    header += source.readline()
                stored = np.frombuffer(source.read(), dtype=PointCloudExporter.vertexDtype)
            self.assertIn(b"element vertex 3\n", header)
            np.testing.assert_allclose(np.column_stack([stored[name] for name in ("x", "y", "z")]), points)
            np.testing.assert_array_equal(np.column_stack([stored[name] for name in ("red", "green", "blue")]), colors)


if __name__ == "__main__":
    unittest.main()
