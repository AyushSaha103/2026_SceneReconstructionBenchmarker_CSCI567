# VGGT Batch Reconstruction, Alignment & Benchmarking Task (Tony & Jack)

## Resources & Context
- **Dataset**: Sample videos and per-scene `camera_intrinsics.json` files are in this [Google Drive folder](https://drive.google.com/drive/folders/1ciP1mdhrqq-Wps2RhcQJbe6XjiUaewAZ?usp=sharing), which you can place into the `Inputs/` folder.
- **CLEAN CODE CONVENTIONS**: STRICTLY FOLLOW [Docs/clean_code_structure_and_naming_conventions.md](../Docs/clean_code_structure_and_naming_conventions.md) (`Helpers/<snake_case>.py` matching `PascalCase` module classes, specific `camelCase` function/variable names, and loading models/configs explicitly once at startup).
- **Overlap input contract**: `FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(...)` now returns a dictionary containing `outputVideoFilePath`, `metadataFilePath`, and `selectedFrameCount` (plus `cameraIntrinsicsFilePath` when supplied). See [Docs/frame_overlap/README.md](../Docs/frame_overlap/README.md). Preserve **every** frame of its output MP4: set this task's constant-interval sampler to the encoded FPS so `frameStep = 1`, or decode all frames directly. Further skipping changes adjacent overlap. Use metadata to avoid batches spanning segment resets and to inspect outside-tolerance selections. Adjacent overlap does not establish all-pairs overlap within a batch.
- **Compute Constraint**: Run VGGT on **CPU** using consecutive batches of **10 frames** (`batchSize = 10`) to keep CPU runtime feasible. [If 10 is infeasible for your CPU, you may use whatever maximum amount is.]

---

## Tasks

### 1. Verify & Run the Existing Scene Reconstruction Codebase
Make sure you can run the current pipeline (`run_yolo_depth_point_cloud_reconstruction.py`), where `pointCloud` is an `o3d.geometry.PointCloud`. It currently supports:
- `YoloDepthPointCloudReconstructor.inferYoloDepthMapFromRgbFrame(rgbFrame, depthModel)` -> `depthMap` *(YOLO depth inference)*
- `YoloDepthPointCloudReconstructor.projectRgbdFrameToPointCloud(rgbFrame, depthMap, cameraIntrinsics)` -> `pointCloud` (`o3d.geometry.PointCloud`)
- `PointCloudAndCameraTrajectoryViewer.updatePointCloudAndCameraPose(pointCloud, cameraExtrinsicMatrix=None)` *(live Open3D viewer for a single `pointCloud` and extrinsic)*

### 2. Implement Constant-Interval Frame Skipping & Batching
Create `Helpers/constant_interval_video_frame_sampler.py` with module `ConstantIntervalVideoFrameSampler`:
- `ConstantIntervalVideoFrameSampler.sampleVideoFramesAtConstantInterval(videoFilePath: str, targetFps: float)` -> `list[np.ndarray]`
  - Open `videoFilePath` via `cv2.VideoCapture` and read its native FPS (e.g., `~30 FPS`).
  - Compute `frameStep = max(1, round(nativeFps / targetFps))` (e.g., `10` for `30 FPS -> 3 FPS`).
  - Keep only frames where `frameIndex % frameStep == 0` so kept frames have an exact constant gap.
  - Convert kept frames from BGR to RGB (`uint8`, `(H, W, 3)`) and return the list.
- `ConstantIntervalVideoFrameSampler.groupFramesIntoConsecutiveBatches(rgbFrames: list[np.ndarray], batchSize: int = 10)` -> `list[list[np.ndarray]]`
  - Slice `rgbFrames` into consecutive, non-overlapping chunks of `batchSize` frames (`0..9`, `10..19`, etc.).
  - Explicitly drop (or handle) any final remainder smaller than `batchSize` so every batch has an exact known size.

### 3. Run VGGT (CPU, Batch Size = 10) & Document Its Outputs
Create `Helpers/vggt_batch_scene_reconstructor.py` with module `VggtBatchSceneReconstructor`:
- `VggtBatchSceneReconstructor.runVggtInferenceOnFrameBatch(rgbFrameBatch: list[np.ndarray], vggtModel: Any)` -> `dict[str, Any]`
  - Load `vggtModel` once at startup on **CPU** and pass it in explicitly (do not reload per batch).
  - Preprocess the 10-frame `rgbFrameBatch` into VGGT's expected input tensor format.
  - Run a forward pass under `torch.no_grad()` and return the output dictionary.
  - Inspect, understand, and document every returned key, tensor shape, dtype, and coordinate/unit convention (3D points, depth, confidence, extrinsics, intrinsics).

### 4. Add Multi-Frame VGGT-to-PointCloud Conversion
Update `Helpers/vggt_batch_scene_reconstructor.py` (`VggtBatchSceneReconstructor`):
- `VggtBatchSceneReconstructor.convertRgbFrameBatchToPointCloud(rgbFrameBatch: list[np.ndarray], vggtModel: Any)` -> `o3d.geometry.PointCloud`
  - Call `runVggtInferenceOnFrameBatch(rgbFrameBatch, vggtModel)` on the 10-frame batch.
  - Extract predicted 3D point coordinates, filtering out non-finite (`NaN`/`Inf`) if any exist.
  - Return the resulting point cloud result as an `o3d.geometry.PointCloud` object. Make sure it is colored.
- `VggtBatchSceneReconstructor.extractCameraExtrinsicMatrices(vggtOutputs: dict[str, Any])` -> `list[np.ndarray]`
  - Extract VGGT's predicted camera poses for the 10 frames in `vggtOutputs`.
  - Convert each pose into a `4x4` `float64` camera-to-world extrinsic matrix (`np.ndarray`) and return the list of 10 matrices.

### 5. Implement Point-Cloud Alignment (SVD) & Chamfer Comparison
Create `Helpers/point_cloud_alignment_and_chamfer_comparator.py` with module `PointCloudAlignmentAndChamferComparator`:
- `PointCloudAlignmentAndChamferComparator.alignSourcePointCloudToReferenceWithSvd(sourcePointCloud: o3d.geometry.PointCloud, referencePointCloud: o3d.geometry.PointCloud)` -> `o3d.geometry.PointCloud`
  - Keep `referencePointCloud` fixed as the anchor.
  - Solve for the optimal **translation, uniform scale, and 3D rotation via SVD** (Umeyama alignment) mapping `sourcePointCloud` onto `referencePointCloud`.
  - Return a transformed copy of `sourcePointCloud` without mutating either input. *(Always run this before comparing two point clouds.)*
- `PointCloudAlignmentAndChamferComparator.computeChamferDistanceBetweenPointClouds(firstAlignedPointCloud: o3d.geometry.PointCloud, secondAlignedPointCloud: o3d.geometry.PointCloud)` -> `float`
  - Take two point clouds already aligned in the same frame via `alignSourcePointCloudToReferenceWithSvd`.
  - Compute symmetric nearest-neighbor distances (e.g., `compute_point_cloud_distance` in both directions: `first -> second` and `second -> first`).
  - Return the combined scalar `float` Chamfer Distance score.
  - you actually have some freedom to design the comparison metrics for point cloud comparison

### 6. Update the 3D Viewer for Multi-Extrinsic Visualization
Update `Helpers/point_cloud_and_camera_trajectory_viewer.py` (`PointCloudAndCameraTrajectoryViewer`):
- `PointCloudAndCameraTrajectoryViewer.updatePointCloudAndCameraPoses(pointCloud: o3d.geometry.PointCloud, cameraExtrinsicMatrices: Optional[list[np.ndarray]] = None)` -> `bool`
  - Replace the single-extrinsic limit so the viewer accepts a `list[np.ndarray]` of `4x4` camera-to-world matrices (e.g., all 10 poses from one VGGT batch).
  - Render `pointCloud` directly in its existing world coordinates (do not re-transform `pointCloud` by an extrinsic when viewing a world-frame VGGT batch) simultaneously with **one wireframe camera frustum (`buildCameraFrustumWireframe`) per matrix** in `cameraExtrinsicMatrices`.
  - Connect the camera positions in sequence as a trajectory trail so all 10 poses and the reconstructed scene can be visually inspected together.
  - Update `run_yolo_depth_point_cloud_reconstruction.py` (e.g., pass `[ORIGIN_EXTRINSIC]`) so the existing YOLO pipeline keeps working with the updated method signature.

### 7. Manually Create a System Architecture Diagram
Hand-draw a simple architecture diagram image following [Docs/architecture_diagram_conventions.md](../Docs/architecture_diagram_conventions.md) (reference: [Docs/current_codebase_architecture_diagram.png](../Docs/current_codebase_architecture_diagram.png)):
- **Scope**: Include both existing modules (`YoloDepthPointCloudReconstructor`, `PointCloudAndCameraTrajectoryViewer`, `ConcatenatedVideoFrameViewer`, driver script) and your new modules (`ConstantIntervalVideoFrameSampler`, `VggtBatchSceneReconstructor`, `PointCloudAlignmentAndChamferComparator`).
- **Live walkthrough (no notes)**: Be able to explain what each module/function does, what objects flow between them, and how the evaluator and visualizer fit together.
- **Live Q&A**: Expect questions on your data structures and math (e.g., projecting RGB + depth to 3D via intrinsics/extrinsics, aligning VGGT point clouds via SVD, and computing Chamfer Distance).
