# Live 3D Depth (`yolo26n-depth` + Point Cloud Trajectory Viewer + Comparison Viewer)

Infers dense depth maps with Ultralytics YOLO Depth Nano (`Models/yolo26n-depth.pt`) from either an `.mp4` scene video or live webcam at its original FPS, renders the 3D point cloud on every YOLO depth inference in `PointCloudAndCameraTrajectoryViewer` with camera extrinsics asserted frozen at the origin (while preserving full extrinsic-plotting support in `Helpers/point_cloud_and_camera_trajectory_viewer.py`), and displays live video + depth heatmaps concurrently in `ConcatenatedVideoFrameViewer`.

## Files
- `run_yolo_depth_point_cloud_reconstruction.py` — Main runnable driver script (`openConfiguredVideoCaptureSource` and `runYoloDepthPointCloudReconstruction`).
- `Helpers/yolo_depth_point_cloud_reconstructor.py` — `YoloDepthPointCloudReconstructor` (`inferYoloDepthMapFromRgbFrame`, `projectRgbdFrameToPointCloud`, `colorizeDepthMapToBgrHeatmap`).
- `Helpers/point_cloud_and_camera_trajectory_viewer.py` — `PointCloudAndCameraTrajectoryViewer` exposing `updatePointCloudAndCameraPoses(pointCloud, cameraExtrinsicMatrices=None)`: the point cloud in its own world coordinates, one camera frustum per `4x4` camera-to-world matrix, a trajectory trail through the camera centres, and a horizontal `X–Z` ground grid.
- `Helpers/point_cloud_alignment_and_chamfer_comparator.py` — `PointCloudAlignmentAndChamferComparator`: `alignSourcePointCloudToReferenceWithSvd` (scale + rotation + translation via scaled ICP with Umeyama SVD, no point correspondences needed), `computeChamferDistanceBetweenPointClouds`, and `computeAccuracyCompletenessAndChamferMetrics`.
- `Helpers/concatenated_video_frame_viewer.py` — Concurrent horizontally concatenated video stream viewer (`ConcatenatedVideoFrameViewer`).
- `Models/yolo26n-depth.pt` — Ultralytics YOLO Depth Nano checkpoint.
- `Inputs/Webcam/camera_intrinsics.json` — Dell webcam pinhole intrinsics using the `Inputs/GooglePixelVideos/*/camera_intrinsics.json` schema.
- `Inputs/GooglePixelVideos/` — Scene sub-folders (`9648`, `9649`), each containing `.mp4` video and `camera_intrinsics.json`.

## Usage (No CLI Args)
Edit the top-level global parameters in `run_yolo_depth_point_cloud_reconstruction.py`:
- `INPUT_MODE = "mp4"` (default; set to `"webcam"` for live Dell webcam streaming)
- `SCENE_DIR = BASE_DIR / "Inputs" / "GooglePixelVideos" / "9648"`
- `MP4_LOOP = False`

Then run:
```bash
python run_yolo_depth_point_cloud_reconstruction.py
```

### Controls
- **Point Cloud & Camera Trajectory Viewer**: Left-drag to orbit, scroll to zoom, right-drag to pan, close (`X`) to exit.
- **Comparison Viewer**: Press `Q` / `Esc` or close (`X`) to exit.
