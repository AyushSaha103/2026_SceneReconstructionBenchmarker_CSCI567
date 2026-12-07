"""Open3D viewer for live 3D point clouds, camera frustum, trajectory trail, and ground grid."""

from __future__ import annotations

from typing import Optional

import numpy as np
import open3d as o3d


class PointCloudAndCameraTrajectoryViewer:
    """Non-blocking Open3D viewer keeping the latest point cloud, camera frustum, and trail visible."""

    def __init__(self, windowTitle: str = "Live 3D Depth — Point Cloud & Trajectory Viewer", windowWidth: int = 1280, windowHeight: int = 720) -> None:
        self._visualizer = o3d.visualization.Visualizer()
        if not self._visualizer.create_window(window_name=windowTitle, width=windowWidth, height=windowHeight):
            raise RuntimeError("Failed to create Open3D visualizer window.")
        if (renderOption := self._visualizer.get_render_option()) is not None:
            renderOption.background_color, renderOption.point_size = np.array([0.06, 0.07, 0.09], dtype=np.float64), 2.5

        self._pointCloud = o3d.geometry.PointCloud()
        self._cameraFrustum = self.buildCameraFrustumWireframe()
        self._trajectoryPoints: list[list[float]] = []
        self._trajectoryLines = o3d.geometry.LineSet()
        self._originAxes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25)
        self._groundGrid = self.buildHorizontalGroundGrid()
        self._isSceneInitialized, self.isWindowOpen = False, True

    @staticmethod
    def buildCameraFrustumWireframe(
        cameraExtrinsicMatrix: Optional[np.ndarray] = None,
        frustumScale: float = 0.25,
        lineColor: tuple[float, float, float] = (0.0, 0.9, 1.0),
    ) -> o3d.geometry.LineSet:
        """Create a wireframe camera frustum transformed by an optional 4x4 camera-to-world matrix."""
        halfWidth, halfHeight = frustumScale * 0.65, frustumScale * 0.48
        frustumVertices = np.array(
            [[0, 0, 0], [-halfWidth, -halfHeight, frustumScale], [halfWidth, -halfHeight, frustumScale], [halfWidth, halfHeight, frustumScale], [-halfWidth, halfHeight, frustumScale]],
            dtype=np.float64,
        )
        frustumEdges = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]], dtype=np.int32)
        frustumLineSet = o3d.geometry.LineSet(o3d.utility.Vector3dVector(frustumVertices), o3d.utility.Vector2iVector(frustumEdges))
        frustumLineSet.colors = o3d.utility.Vector3dVector(np.tile(lineColor, (len(frustumEdges), 1)))
        if cameraExtrinsicMatrix is not None:
            extrinsicMatrix = np.asarray(cameraExtrinsicMatrix, dtype=np.float64)
            if extrinsicMatrix.shape != (4, 4):
                raise ValueError(f"cameraExtrinsicMatrix must be 4x4, got {extrinsicMatrix.shape}")
            frustumLineSet.transform(extrinsicMatrix)
        return frustumLineSet

    @staticmethod
    def buildHorizontalGroundGrid(halfExtent: float = 80.0, gridStep: float = 2.0, yLevel: float = 1.0, majorLineInterval: int = 5) -> o3d.geometry.LineSet:
        """Create a horizontal X-Z ground grid at y = yLevel."""
        stepCount = max(1, int(round(halfExtent / gridStep)))
        extentLimit = stepCount * gridStep
        gridPoints, gridEdges, gridColors = [], [], []
        for stepIndex in range(-stepCount, stepCount + 1):
            coordinateValue = stepIndex * gridStep
            lineColor = (0.31, 0.36, 0.46) if (majorLineInterval > 0 and stepIndex % majorLineInterval == 0) else (0.19, 0.22, 0.28)
            baseVertexIndex = len(gridPoints)
            gridPoints.extend([[coordinateValue, yLevel, -extentLimit], [coordinateValue, yLevel, extentLimit], [-extentLimit, yLevel, coordinateValue], [extentLimit, yLevel, coordinateValue]])
            gridEdges.extend([[baseVertexIndex, baseVertexIndex + 1], [baseVertexIndex + 2, baseVertexIndex + 3]])
            gridColors.extend([lineColor, lineColor])
        groundGrid = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.asarray(gridPoints, dtype=np.float64)), o3d.utility.Vector2iVector(np.asarray(gridEdges, dtype=np.int32)))
        groundGrid.colors = o3d.utility.Vector3dVector(np.asarray(gridColors, dtype=np.float64))
        return groundGrid

    def _initializeViewerScene(self, pointCoordinates: np.ndarray) -> None:
        for geometryIndex, geometryItem in enumerate((self._pointCloud, self._cameraFrustum, self._trajectoryLines, self._originAxes, self._groundGrid)):
            self._visualizer.add_geometry(geometryItem, reset_bounding_box=(geometryIndex == 0))
        if (viewControl := self._visualizer.get_view_control()) is not None:
            viewControl.set_constant_z_near(0.05)
            viewControl.set_constant_z_far(5000.0)
            viewControl.set_up([0.0, -1.0, 0.0])
            viewControl.set_front([0.15, -0.25, -1.0])
            medianPoint = np.median(pointCoordinates, axis=0) if pointCoordinates.size > 0 else np.array([0.0, 0.0, 2.0 / 0.6])
            viewControl.set_lookat([float(medianPoint[0]), float(medianPoint[1]), float(medianPoint[2] * 0.6)])
            viewControl.set_zoom(0.45)
        self._isSceneInitialized = True

    def updatePointCloudAndCameraPose(self, pointCloud: o3d.geometry.PointCloud, cameraExtrinsicMatrix: Optional[np.ndarray] = None) -> bool:
        """Update rendered colored point cloud and camera frustum; persist until next update."""
        if not self.isWindowOpen:
            return False
        extrinsicMatrix = None if cameraExtrinsicMatrix is None else np.asarray(cameraExtrinsicMatrix, dtype=np.float64)
        if extrinsicMatrix is not None and extrinsicMatrix.shape != (4, 4):
            raise ValueError(f"cameraExtrinsicMatrix must be 4x4, got {extrinsicMatrix.shape}")

        pointCoordinates = np.asarray(pointCloud.points, dtype=np.float64)
        if extrinsicMatrix is not None and pointCoordinates.size > 0:
            pointCoordinates = (extrinsicMatrix[:3, :3] @ pointCoordinates.T).T + extrinsicMatrix[:3, 3]
        self._pointCloud.points = o3d.utility.Vector3dVector(pointCoordinates)
        self._pointCloud.colors = o3d.utility.Vector3dVector(np.asarray(pointCloud.colors, dtype=np.float64))

        updatedFrustum = self.buildCameraFrustumWireframe(extrinsicMatrix)
        self._cameraFrustum.points, self._cameraFrustum.lines, self._cameraFrustum.colors = (
            updatedFrustum.points,
            updatedFrustum.lines,
            updatedFrustum.colors,
        )

        cameraPosition = extrinsicMatrix[:3, 3].tolist() if extrinsicMatrix is not None else [0.0, 0.0, 0.0]
        if not self._trajectoryPoints or np.linalg.norm(np.array(cameraPosition) - np.array(self._trajectoryPoints[-1])) > 1e-4:
            self._trajectoryPoints.append(cameraPosition)
        if len(self._trajectoryPoints) >= 2:
            trajectorySegments = np.array([[segmentIndex, segmentIndex + 1] for segmentIndex in range(len(self._trajectoryPoints) - 1)], dtype=np.int32)
            self._trajectoryLines.points = o3d.utility.Vector3dVector(np.asarray(self._trajectoryPoints, dtype=np.float64))
            self._trajectoryLines.lines = o3d.utility.Vector2iVector(trajectorySegments)
            self._trajectoryLines.colors = o3d.utility.Vector3dVector(np.tile((1.0, 0.65, 0.0), (len(trajectorySegments), 1)))

        if not self._isSceneInitialized:
            self._initializeViewerScene(pointCoordinates)
        else:
            for geometryItem in (self._pointCloud, self._cameraFrustum, *([self._trajectoryLines] if len(self._trajectoryPoints) >= 2 else [])):
                self._visualizer.update_geometry(geometryItem)
        return self.pollViewerWindowEvents()

    def pollViewerWindowEvents(self) -> bool:
        """Process Open3D UI events so orbit, pan, and zoom stay responsive."""
        if not self.isWindowOpen:
            return False
        self.isWindowOpen = self._visualizer.poll_events()
        self._visualizer.update_renderer()
        return self.isWindowOpen

    def closeViewerWindow(self) -> None:
        """Close and destroy the Open3D visualizer window."""
        self.isWindowOpen = False
        self._visualizer.destroy_window()
