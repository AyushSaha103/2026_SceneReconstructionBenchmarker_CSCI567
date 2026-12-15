# Live 3D Depth (`yolo26n-depth` + Point Cloud Trajectory Viewer + Comparison Viewer)

For the **1,490-case full parallax experiment**, use the [four-part Colab workflow and evaluation README](Docs/full_experiment_README.md). Each teammate gets a distinct notebook, with fixed whole-anchor assignments, separate RGB/GT ZIP inputs, resumable inference, and fixed-anchor evaluation. The original 25-set workflow below remains available.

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

## VGGT on the parallax sets (No CLI Args)
VGGT-1B runs on Connor's 25 ReplicaCAD parallax sets: views `V02 V05 V13 V24 V34` × `baseline_0000mm … baseline_1000mm`, 10 frames each. Inference and evaluation are separate steps, so inference can run once (on a GPU or the CPU) and evaluation can be repeated from the saved predictions.

1. **Inference**, `run_vggt_parallax_set_inference.py`: runs all 25 sets by default and saves `Outputs/vggt_parallax_predictions/<view>/<baseline>/vggt_predictions_batch_0.npz` (raw VGGT outputs, about 50 MB per set). It uses CUDA when available. On a CPU-only Mac a set takes about 2.5 minutes. Sets that are already saved are skipped, so a stopped run resumes.
   - **On Colab:** open `run_vggt_parallax_set_inference_on_colab.ipynb` in Google Colab, pick a T4 GPU and Run all. It clones this branch, fetches Connor's `Examples/`, downloads the weights and saves a zip of the predictions to Google Drive. Unzip it in the repository root.
2. **Evaluation**, `evaluate_vggt_parallax_predictions.py`: scores every saved set into `Outputs/vggt_parallax_evaluation/<view>/<baseline>/` with `VggtReconstructionEvaluator`, then writes the sweep across sets to `Outputs/vggt_parallax_evaluation/sweep/` (`sweep_summary.txt`, `metrics.csv`, and curves against camera baseline with one line per view).

How the scoring works:
- `ReplicaCadParallaxSetReader` writes the evaluator's inputs into the output folder. Ground truth is moved into the batch's first camera frame, which is VGGT's world frame: the reference cloud plus `ground_truth_frames_in_first_camera_frame.npz` (per-frame depth, cameras, K, and the view's shared-region pixel mask).
- Connor's 518x392 images are VGGT's input size, so every predicted pixel pairs with the ground-truth pixel at the same position. The evaluator aligns each output (depth with cameras, and the point map) on those pairs instead of ICP. Open3D RANSAC gives a robust start (inlier distance 2% of the scene diagonal, fixed seed), then 5 Umeyama refits use the best-matching 80% of pairs, so badly predicted regions such as windows cannot pull the alignment. Every pixel is still scored. It reports depth AbsRel and δ<1.25, median point error, camera center and rotation error, and the same depth and point scores on the shared region that every baseline sees. Distances are in meters. As a cross-check that needs no 3D alignment, it also reports depth AbsRel with one median depth scale per set (`depthMedianScaledAbsoluteRelativeError`).
- Without ground-truth frames (for example the Pixel videos), the evaluator keeps its ICP alignment.
- Geometry uses VGGT's published pose inversion and depth unprojection, Open3D's paired similarity estimator (also for rigid fits with scale disabled), and SciPy's exact KD-tree nearest neighbors. The RANSAC/refit settings, sampling, and metric definitions are unchanged.

Setup:
- Connor's data at `ReplicaCAD_Parallax_Handoff/Examples/` (from the `connor_parallax` branch).
- Install VGGT: `pip install --no-deps "vggt @ git+https://github.com/facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce"` plus `einops safetensors huggingface_hub open3d scipy plotly matplotlib` (torch and torchvision installed separately).
- Weights: put VGGT-1B at `Models/vggt_1b.pt` (https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt), or leave it absent to download `facebook/VGGT-1B` (about 5 GB).

```bash
python run_vggt_parallax_set_inference.py
python evaluate_vggt_parallax_predictions.py
```

Tests: `python -m unittest discover -s Tests -t . -v`
