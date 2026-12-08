# Scene reconstruction tools: live YOLO depth and frame overlap sampling

## Frame overlap sampling

Select frames from an MP4 at a requested consecutive image-area overlap, then export a 480 × 360, 5 FPS video and selection metadata. The default OpenCV PyrLK backend runs independently of YOLO, VGGT, and Open3D. Overlap is a homography-based estimate; general 3D covisibility requires separate ground-truth validation.

See the **[feature README](Docs/frame_overlap/README.md)** for changes, configuration, architecture, output contracts, limitations, and demo/testing instructions. The [architecture diagram](Docs/frame_overlap/architecture_diagram.png) follows the repository's diagram conventions.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-overlap.txt
python create_synthetic_frame_overlap_demo.py
python -m unittest discover -s Tests -v
```

For team footage, configure `run_frame_overlap_video_sampling.py` and run `python run_frame_overlap_video_sampling.py`. Preserve every output frame in downstream VGGT sampling; further skipping changes overlap.

## Live 3D depth (`yolo26n-depth`)

Infers dense depth maps with Ultralytics YOLO Depth Nano (`Models/yolo26n-depth.pt`) from sequential `.mp4` frames or the latest webcam frame, renders the 3D point cloud on every YOLO depth inference in `PointCloudAndCameraTrajectoryViewer` with camera extrinsics asserted frozen at the origin (while preserving full extrinsic-plotting support in `Helpers/point_cloud_and_camera_trajectory_viewer.py`), and displays live video + depth heatmaps concurrently in `ConcatenatedVideoFrameViewer`. Supply the model checkpoint, videos, and viewer dependencies separately; the headless overlap environment above does not install them.

## Files
- `run_yolo_depth_point_cloud_reconstruction.py` — Main runnable driver script (`openConfiguredVideoCaptureSource` and `runYoloDepthPointCloudReconstruction`).
- `Helpers/yolo_depth_point_cloud_reconstructor.py` — `YoloDepthPointCloudReconstructor` (`inferYoloDepthMapFromRgbFrame`, `projectRgbdFrameToPointCloud`, `colorizeDepthMapToBgrHeatmap`).
- `Helpers/point_cloud_and_camera_trajectory_viewer.py` — `PointCloudAndCameraTrajectoryViewer` exposing `updatePointCloudAndCameraPose(pointCloud, cameraExtrinsicMatrix=None)` with camera frustum, trajectory trail, and horizontal `X–Z` ground grid.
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
