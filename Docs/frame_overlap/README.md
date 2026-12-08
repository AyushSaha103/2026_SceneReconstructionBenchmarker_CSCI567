# Frame overlap video sampling

This feature selects frames from an MP4 according to estimated consecutive image-area overlap, resizes them, and writes an adjusted MP4 plus JSON records. It runs offline without loading YOLO, VGGT, Torch, or Open3D when using the default PyrLK backend.

## Changes

| File | Responsibility |
| --- | --- |
| `run_frame_overlap_video_sampling.py` | No-argument driver; all experiment configuration is grouped at the top. |
| `Helpers/frame_area_overlap_estimator.py` | `FrameAreaOverlapEstimator`: tracks or matches features, verifies a homography, measures retained reference area. |
| `Helpers/frame_overlap_video_sampler.py` | `FrameOverlapVideoSampler`: selects frames, encodes the MP4, verifies decoding, and records metadata. |
| `Helpers/synthetic_overlap_video_generator.py` | `SyntheticOverlapVideoGenerator`: creates reproducible planar-motion demo/test inputs. |
| `create_synthetic_frame_overlap_demo.py` | Creates a source clip and outputs for overlap settings 1.0, 0.8, and 0.5. |
| `Tests/test_frame_overlap_sampling.py` | Geometry, tracking, selection, encoding, and failure-path checks using standard-library `unittest`. |
| `requirements-overlap.txt` | Dependencies for the default backend. |

`Helpers/__init__.py` now stays lightweight. The YOLO driver imports its three helpers from their concrete modules; its inference and viewer behavior is unchanged. Other callers must likewise replace `from Helpers import ClassName` with an explicit module import. Generated videos, metadata, the synthetic input directory, and `.venv/` are ignored by Git.

## Architecture

![Frame overlap sampling architecture](architecture_diagram.png)

The diagram follows the repository conventions: helper classes are named containers, functions touch vertically, core functions are highlighted, and arrows point **from callee to caller** with the exact returned variables. Synthetic-input generation is a separate demo entry point.

The editable vector source is [architecture_diagram.svg](architecture_diagram.svg). With `rsvg-convert` installed, regenerate the PNG from the repository root:

```bash
rsvg-convert Docs/frame_overlap/architecture_diagram.svg -o Docs/frame_overlap/architecture_diagram.png
```

## Install

Run commands from the repository root. Python 3.10 or newer is required. A dedicated environment keeps the headless video dependencies separate from the interactive YOLO/Open3D application:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-overlap.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell, then use the same `python` commands. Do not install both `opencv-python` and `opencv-python-headless` into the same environment. The interactive viewers need a GUI-enabled OpenCV installation; this tool does not open windows.

Install [FFmpeg](https://ffmpeg.org/download.html) with `libx264` on PATH for H.264 output. `VIDEO_CODEC = "auto"` uses FFmpeg if available, otherwise OpenCV `mp4v` and a recorded warning. `"h264"` requires FFmpeg; `"mp4v"` explicitly selects the fallback. A present FFmpeg that lacks libx264 produces an actionable encoding error rather than a silent codec change.

## Quick demo without team videos or model weights

```bash
python create_synthetic_frame_overlap_demo.py
```

This writes:

```text
Inputs/SyntheticOverlap/
  translated_texture.mp4
  translated_texture.planar_truth.json
  camera_intrinsics.json
Outputs/FrameOverlap/Demo/
  translated_texture_overlap_1.mp4
  translated_texture_overlap_0.8.mp4
  translated_texture_overlap_0.5.mp4
  ... corresponding .overlap.json and .camera_intrinsics.json sidecars
```

The source has 241 frames at 30 FPS, with a textured plane moving left by four pixels per frame. For two source indices separated by `indexGap`, its analytic retained area is `max(0, 1 - indexGap * 4 / 480)`. This validates planar image motion, not general 3D covisibility.

The demo prints selected-frame counts, reset counts, and maximum error against that analytic overlap. It deliberately overwrites its own generated demo files so it can be rerun.

Reference run with Python 3.14.7, OpenCV 4.14.0, NumPy 2.5.5, and FFmpeg 7.1.1:

| Target | Selected frames | Typical measured overlap | Tracking resets | Output duration at 5 FPS |
| --- | ---: | ---: | ---: | ---: |
| 1.0 | 241 | Not measured; keep-all policy | 0 | 48.2 seconds |
| 0.8 | 11 | 0.8083 | 0 | 2.2 seconds |
| 0.5 | 5 | 0.5083 | 0 | 1.0 second |

Maximum analytic overlap error was zero at the demo's grid resolution. Exact counts can vary with tracking/library versions. The demo tolerance is 0.01; it chooses the first estimate within tolerance, so 0.8083 is a successful selection for target 0.8.

For a walkthrough, open the three MP4s, then inspect the 0.8 metadata. Show that source-frame indices increase by about 23 while output-frame indices increase by one. Point out `withinTargetTolerance`, the homography, and the fit diagnostics. Compare the 0.5 indices, whose gaps are larger. The keep-all clip plays slower than the source because all 241 frames are encoded at 5 FPS.

To check encoding independently:

```bash
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames -of json Outputs/FrameOverlap/Demo/translated_texture_overlap_0.8.mp4
```

With FFmpeg enabled, expect H.264, `yuv420p`, 480 × 360, and `5/1` FPS. Actual Windows Media Player playback must be checked on a Windows machine; the macOS checks establish encoding properties and complete decodability.

## Use a real video

Edit the constants in `run_frame_overlap_video_sampling.py`, then run:

```bash
python run_frame_overlap_video_sampling.py
```

| Setting | Default / meaning |
| --- | --- |
| `INPUT_VIDEO_PATH` | `Inputs/GooglePixelVideos/9648/9648.mp4`; supply the video separately. |
| `CAMERA_INTRINSICS_PATH` | Adjacent `camera_intrinsics.json`; set explicitly to `None` if unavailable. |
| `OUTPUT_DIR` | `Outputs/FrameOverlap/` |
| `TARGET_OVERLAP` | 0.8, a **directional** fraction of the current selected keyframe retained in the next selected frame. |
| `OVERLAP_TOLERANCE` | 0.03; allowed absolute difference from the target. |
| `TARGET_FPS` | 5; output playback FPS, independent of variable source-frame gaps. |
| `OUTPUT_WIDTH`, `OUTPUT_HEIGHT` | 480, 360; positive even dimensions. |
| `FLOW_METHOD` | `"pyrlk"`; optional `"xfeat"` described below. |
| `ESTIMATOR_PARAMETERS` | Feature count, RANSAC, spatial support, tracking error, and grid-resolution thresholds. |
| `VIDEO_CODEC` | `"auto"`, `"h264"`, or `"mp4v"`. |
| `OVERWRITE_OUTPUTS` | `False`; protects existing named outputs. |
| `RANDOM_SEED` | 567; seeds OpenCV RANSAC and is recorded with runtime versions. |

Output names include the source stem and target, such as `9648_overlap_0.8.mp4`. To compare additional targets, change `TARGET_OVERLAP` and rerun. Changing other settings with the same target requires a different output directory or explicit overwrite.

## How overlap and selection work

1. Keep the first frame as the keyframe.
2. With PyrLK, detect corners and track them through **every consecutive source frame**, retaining their original keyframe coordinates. Reject failed and inconsistent forward/backward tracks. With XFeat, directly match the keyframe and candidate instead.
3. Fit a keyframe-to-candidate homography using RANSAC. Check inlier count, ratio, reprojection error, spatial support in both images, and mapping validity. Homographies are re-estimated from original keyframe coordinates rather than composed through time. Optical-flow tracking can still drift.
4. Project centers of equal-area cells covering the entire keyframe through that mapping. Overlap is the fraction inside the candidate image. Cell occupancy by matched features is **not** the overlap measure. Convex-hull area is used only to reject poorly supported fits.
5. Select the first candidate within tolerance. If overlap crosses below the target without entering tolerance, choose the closer of the two bracketing frames and flag it as outside tolerance. If the earlier candidate wins, reprocess the lookahead frame against the new keyframe.
6. Reset features after selection and continue. Resize selected frames directly to the requested dimensions, encode them without overlays, then decode the complete output to verify frame count, dimensions, and FPS.

The application is single-threaded. Image buffering is bounded; JSON selection records use memory proportional to the number of selected frames.

Special cases are explicit:

- **Target 1.0:** keep every source frame and skip overlap measurement. It does not assert 100% overlap.
- **Unknown overlap:** weak fits and missing matches produce `null`, never an inferred zero. Keep the current frame as an `unreliableReset`, start a new segment, and report the reason.
- **Scene cuts:** use that same reset path. The software does not claim to distinguish a cut from tracking failure. A bad fit that passes quality checks can still escape detection.
- **Static footage/unattained targets:** retain the first frame and any valid selections already made; report the unselected tail. Do not force the final frame into the output.
- **Target 0.0:** accepted, but generally cannot be certified by feature matching once all shared content disappears. Inspect resets and outside-tolerance records; an output filename is not evidence that zero overlap was achieved.

## Output contract and reconstruction integration

```python
from Helpers.frame_area_overlap_estimator import FrameAreaOverlapEstimator
from Helpers.frame_overlap_video_sampler import FrameOverlapVideoSampler

overlapEstimator = FrameAreaOverlapEstimator()
samplingResult = FrameOverlapVideoSampler.sampleVideoFramesAtTargetOverlap(
    videoMp4FilePath="Inputs/GooglePixelVideos/9648/9648.mp4",
    outputVideoFilePath="Outputs/FrameOverlap/9648_overlap_0.8.mp4",
    overlapEstimator=overlapEstimator,
    targetOverlap=0.8,
)
adjustedVideoFilePath = samplingResult["outputVideoFilePath"]
```

The result contains `outputVideoFilePath`, `metadataFilePath`, `selectedFrameCount`, and, when supplied, `cameraIntrinsicsFilePath`. It contains no open video capture or image list.

The `.overlap.json` includes configuration, seed, runtime versions, source dimensions/FPS, output verification, summary counts, and one record per selected frame. Each record identifies its source index/time, previous selected reference, output index, segment, selection reason, target-tolerance status, and fit diagnostics. Decoder timestamps are used when available; `sourceTimestampBasis = "nominalFps"` identifies FPS-derived fallback timestamps. These timestamps should not be interpreted as precision sensor synchronization.

If supplied, intrinsics use the existing `full_resolution` schema. Horizontal and vertical focal lengths/principal points are scaled independently into a `.camera_intrinsics.json` sidecar. Directly resizing 16:9 to 4:3 **stretches the image**; it does not crop or pad it. Supplying calibration is optional and does not make it ground truth.

For the existing YOLO driver, set `MP4_VIDEO_PATH` to the adjusted MP4 and `MP4_INTRINSICS_PATH` to its calibration sidecar. Its live viewers still need their original dependencies and model weights.

For the planned VGGT sampler, **preserve every selected frame**. Read all adjusted-video frames, or configure the proposed constant-interval sampler with `targetFps` equal to the encoded FPS so `frameStep = 1`. Convert decoded BGR images to RGB at that boundary. Further frame skipping changes adjacent overlap. Do not build a research batch across `segmentIndex` boundaries, and inspect any outside-tolerance selections.

An adjacent-pair target does not specify all-pairs overlap, first-to-last overlap, or total scene coverage within a ten-frame batch. Those remain separate experimental quantities. The compressed MP4 is also a lossy representation, so keep codec settings consistent across conditions.

## Optional XFeat backend

The adapter uses the upstream [`match_xfeat`](https://github.com/verlab/accelerated_features/blob/main/modules/xfeat.py) API and its mutual nearest-neighbor matches, followed by the same RANSAC/quality checks. No learned model is loaded in the default path.

To enable it, obtain the upstream code and weights under `Models/`:

```bash
git clone https://github.com/verlab/accelerated_features.git Models/XFeat
python -m pip install torch tqdm
```

Verify `Models/XFeat/weights/xfeat.pt` exists, configure the two XFeat paths in the driver if needed, and set `FLOW_METHOD = "xfeat"`. Use a Python/PyTorch combination supported by PyTorch. The driver calls the local Torch Hub entry with `pretrained=False`, then explicitly loads the local weights once; inference does not trigger downloads. The upstream model chooses CPU or CUDA according to availability.

Only the adapter contract is covered by the default tests. Actual pretrained XFeat inference has not been exercised in the default environment, which contains neither Torch nor the checkpoint.

## Tests

```bash
python -m unittest discover -s Tests -v
```

Checks cover known identity/translation/scale overlap; equal-area sampling on uneven dimensions; singular, reflected, and horizon-crossing mappings; feature dropout; RANSAC outliers; weak spatial support; accumulated PyrLK tracking; textureless frames; the XFeat RGB adapter; nearest-bracket lookahead; keep-all behavior; static footage; translating-video analytic overlap; intrinsics resizing; scene-cut resets; invalid settings/output protection; failure cleanup; codec fallback; and H.264 stream properties. The H.264 property check skips when FFmpeg/FFprobe are absent.

The reference environment passed all 19 tests, including the H.264 check. No team video, original YOLO inference, VGGT inference, pretrained XFeat inference, or Windows GUI playback was tested.

## Measurement limits and ground-truth validation

A homography describes a plane or pure camera rotation. Translating through a 3D scene produces depth-dependent parallax and occlusions that one homography cannot represent. A straight camera path does not remove this limitation. A strong fit may describe the road, wall, background, or a moving object rather than all visible geometry. Match quality is not a calibrated probability that the overlap is correct.

Before using these scores as quantitative scene covisibility in research, validate them against independent ground truth: sample reference pixels with valid depth, unproject using intrinsics, transform using ground-truth poses, project into the candidate, and check positive depth, bounds, and agreement with candidate depth to account for occlusion. Report missing-depth coverage separately. This repository's calibration files contain no such depth/pose data, and model-predicted depth must not substitute for independent ground truth in that validation.

The built-in demo establishes planar behavior only. General 3D validation and real-video quality assessment require additional data.
