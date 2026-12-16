"""Run VGGT on constant-interval batches from one scene video, print the reconstruction, then show it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from vggt.models.vggt import VGGT

from Helpers.constant_interval_video_frame_sampler import ConstantIntervalVideoFrameSampler
from Helpers.point_cloud_and_camera_trajectory_viewer import PointCloudAndCameraTrajectoryViewer
from Helpers.vggt_batch_scene_reconstructor import VggtBatchSceneReconstructor

# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
SCENE_DIR = BASE_DIR / "Inputs" / "GooglePixelVideos" / "9648"
MP4_VIDEO_PATH = str(SCENE_DIR / "9648.mp4")
TARGET_FPS = 3.0
BATCH_SIZE = 10
VGGT_MODEL_ID = "facebook/VGGT-1B"
RECONSTRUCTED_BATCH_COUNT = 1


def showWorldPointCloudAndCameraPoses(
    pointCloud: o3d.geometry.PointCloud,
    cameraExtrinsicMatrices: list[np.ndarray],
    windowTitle: str,
) -> None:
    """Show a world-frame colored cloud with one frustum per camera-to-world pose until the window closes."""
    pointCoordinates = np.asarray(pointCloud.points, dtype=np.float64)
    if pointCoordinates.size == 0:
        raise RuntimeError("VGGT returned no finite points to display.")
    boundingMin, boundingMax = pointCoordinates.min(axis=0), pointCoordinates.max(axis=0)
    sceneDiagonal = max(float(np.linalg.norm(boundingMax - boundingMin)), 1e-6)
    displayPointCloud = pointCloud.voxel_down_sample(sceneDiagonal / 400.0)
    frustumScale = sceneDiagonal * 0.06

    visualizer = o3d.visualization.Visualizer()
    if not visualizer.create_window(window_name=windowTitle, width=1280, height=720):
        raise RuntimeError("Failed to create Open3D visualizer window.")
    if (renderOption := visualizer.get_render_option()) is not None:
        renderOption.background_color, renderOption.point_size = np.array([0.06, 0.07, 0.09], dtype=np.float64), 2.5
    visualizer.add_geometry(displayPointCloud, reset_bounding_box=True)
    for cameraExtrinsicMatrix in cameraExtrinsicMatrices:
        visualizer.add_geometry(PointCloudAndCameraTrajectoryViewer.buildCameraFrustumWireframe(cameraExtrinsicMatrix, frustumScale=frustumScale), reset_bounding_box=False)
    if len(cameraExtrinsicMatrices) >= 2:
        cameraPositions = np.asarray([cameraExtrinsicMatrix[:3, 3] for cameraExtrinsicMatrix in cameraExtrinsicMatrices], dtype=np.float64)
        trajectorySegments = np.array([[segmentIndex, segmentIndex + 1] for segmentIndex in range(len(cameraPositions) - 1)], dtype=np.int32)
        trajectoryLines = o3d.geometry.LineSet(o3d.utility.Vector3dVector(cameraPositions), o3d.utility.Vector2iVector(trajectorySegments))
        trajectoryLines.colors = o3d.utility.Vector3dVector(np.tile((1.0, 0.65, 0.0), (len(trajectorySegments), 1)))
        visualizer.add_geometry(trajectoryLines, reset_bounding_box=False)
    visualizer.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=sceneDiagonal * 0.12), reset_bounding_box=False)
    if (viewControl := visualizer.get_view_control()) is not None:
        viewControl.set_constant_z_near(sceneDiagonal * 0.001)
        viewControl.set_constant_z_far(sceneDiagonal * 40.0)
        viewControl.set_up([0.0, -1.0, 0.0])
        viewControl.set_front([0.15, -0.25, -1.0])
        viewControl.set_lookat(((boundingMin + boundingMax) * 0.5).tolist())
        viewControl.set_zoom(0.45)
    print("Showing the colored point cloud and camera poses. Close the window to finish.")
    visualizer.run()
    visualizer.destroy_window()


def runVggtBatchSceneReconstruction() -> None:
    """Load VGGT once on CPU, print the first batch reconstruction, then open it in the viewer."""
    if RECONSTRUCTED_BATCH_COUNT <= 0:
        raise ValueError(f"RECONSTRUCTED_BATCH_COUNT must be positive, got {RECONSTRUCTED_BATCH_COUNT}")
    if not Path(MP4_VIDEO_PATH).exists():
        raise FileNotFoundError(f"Missing MP4 in {SCENE_DIR}. Place the scene video at {MP4_VIDEO_PATH}.")

    sampledRgbFrames, _sampledFrameIndices = ConstantIntervalVideoFrameSampler.sampleVideoFramesAtConstantInterval(MP4_VIDEO_PATH, TARGET_FPS)
    rgbFrameBatches = ConstantIntervalVideoFrameSampler.groupFramesIntoConsecutiveBatches(sampledRgbFrames, BATCH_SIZE)
    print(f"Sampled {len(sampledRgbFrames)} RGB frames at {TARGET_FPS:g} FPS into {len(rgbFrameBatches)} batches of {BATCH_SIZE}.")
    if len(rgbFrameBatches) == 0:
        raise RuntimeError(f"Need at least {BATCH_SIZE} sampled frames to run one VGGT batch, got {len(sampledRgbFrames)}.")
    rgbFrameBatches = rgbFrameBatches[:RECONSTRUCTED_BATCH_COUNT]
    print(f"Reconstructing {len(rgbFrameBatches)} batch(es), then opening the result.")

    print(f"Loading {VGGT_MODEL_ID} on CPU...")
    vggtModel = VGGT.from_pretrained(VGGT_MODEL_ID).to(torch.device("cpu"))
    vggtModel.eval()

    for batchIndex, rgbFrameBatch in enumerate(rgbFrameBatches):
        print(f"Running VGGT on batch {batchIndex} ({len(rgbFrameBatch)} frames)...")
        vggtOutputs = VggtBatchSceneReconstructor.runVggtInferenceOnFrameBatch(rgbFrameBatch, vggtModel)
        print(VggtBatchSceneReconstructor.describeVggtOutputDictionary(vggtOutputs))
        pointCloud = VggtBatchSceneReconstructor.buildColoredPointCloudFromVggtOutputs(vggtOutputs)
        cameraExtrinsicMatrices = VggtBatchSceneReconstructor.extractCameraExtrinsicMatrices(vggtOutputs)
        print(
            f"Batch {batchIndex}: {len(pointCloud.points)} finite colored points, "
            f"{len(cameraExtrinsicMatrices)} camera-to-world poses."
        )
        showWorldPointCloudAndCameraPoses(pointCloud, cameraExtrinsicMatrices, f"VGGT batch {batchIndex} — colored world points and camera poses")


if __name__ == "__main__":
    runVggtBatchSceneReconstruction()
