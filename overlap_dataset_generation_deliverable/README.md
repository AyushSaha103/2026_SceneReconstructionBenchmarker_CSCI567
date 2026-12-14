# ETH3D frame sampling and visible reference clouds

Choose a dataset and target frame overlap. The pipeline selects RGB images,
associates every selected image with the independent laser points it can see,
and exports their combined visible reference cloud and frame table.

This folder is the final ETH3D-only deliverable. Git contains the download/setup
instructions, formatting code, sampler, visibility logic and tests. Downloaded
datasets, formatted data and generated outputs stay local and are ignored by Git.
All five formatted scenes use **camera 4 only: 1,199 images in five streams**.

Repository-relative location: `overlap_dataset_generation_deliverable/`.

Run the commands below from the repository root. The entry points derive that
root from their own location, so moving/cloning the repository does not require
editing paths. Relative dataset and output arguments also start at that root.

## Quick start

On a fresh checkout, create the environment, download the five scenes, and format
them before sampling (Python 3.10+; validation used Python 3.14.7). The complete
local raw/normalized dataset occupied about 32 GB during validation; leave extra
space for extraction and generated point clouds.

```bash
python3 -m venv overlap_dataset_generation_deliverable/.venv
overlap_dataset_generation_deliverable/.venv/bin/python -m pip install -r overlap_dataset_generation_deliverable/requirements-formatting.txt
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/download_eth3d_training_scenes.py
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/convert_eth3d_many_view_datasets.py
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/sample_eth3d_frames.py
```

See [dataset download/setup instructions](Datasets/README.md) for the exact source
archives, expected frame counts and generated folder layout. Existing local
downloads and matching conversions are reused when these commands run again.

The script's grouped globals default to `delivery_area`, target `0.8`, tolerance
`0.03`, and full source-stream processing. Edit those settings or call the API:

```python
import sys

sys.path.insert(0, "deliverable")  # Import the handoff's modules from the repo root.
from sample_eth3d_frames import sampleEth3dFrames

result = sampleEth3dFrames("delivery_area", 0.8)
# result["outputDirectory"] is the base for result["selectedFrames"] paths.

result = sampleEth3dFrames(
    "forest", 0.5,
    outputDirectory="overlap_dataset_generation_deliverable/Outputs/forest_overlap_50pct_trial",
    overlapTolerance=0.03,
)
```

The import setup above assumes the interpreter starts at the repository root.
`dataset` can also be a scene directory or its normalized `camera_4` directory.
The five names are `delivery_area`, `electro`, `forest`, `playground`, `terrains`.
Overlap is a fraction in **[0,1]**: `0.8` means 80%, not a video frame rate.
With no output path supplied, repeated runs get a new numbered folder. An
explicit existing output folder is protected; choose a new name for that run.

## What a run contains

Default example: `overlap_dataset_generation_deliverable/Outputs/delivery_area_overlap_80pct/`.

```text
sampled_frames.json           # entry point: selected frames and combined view
sampled_frames.jsonl          # one complete associated record per selected frame
sampled_frames.csv            # spreadsheet-readable table with JSON matrix columns
selection/
  rgb/                       # copied selected PNGs for later VGGT input
  selected_frames.json
  pair_scores.jsonl          # every attempted overlap measurement
visible_reference/
  visible_reference.ply      # combined full-resolution independent reference
  source_point_ids.npy       # source cloud row corresponding to each combined point
  visible_frame_counts.npy   # supporting selected-frame count per combined point
  per_frame/*_visible_point_ids.npy
  frame_visibility.jsonl
  visibility_manifest.json
  overlays/                  # first/middle/last selected image diagnostics
  index.html                 # interactive combined/per-frame preview
```

Each frame record contains its original frame number, timestamp, camera ID,
dimensions, K, both extrinsic directions, RGB/depth paths, incoming measured
overlap, visible point count, and the exact source point-ID file for its cloud
view. Source cloud coordinates and native colors are preserved.

The exact per-image view is represented compactly by **source PLY + point IDs**.
It does not need a duplicate multi-million-point PLY for every image. To write
individual PLY files as well, pass `exportPerFramePointClouds=True`. Or materialize
one view after a run:

```python
from pathlib import Path
from Helpers.binary_point_cloud_writer import BinaryPointCloudWriter

base = Path(result["outputDirectory"])
frame = result["selectedFrames"][0]
BinaryPointCloudWriter.exportIndexedPoints(
    base / frame["sourceCloudFilePath"],
    base / frame["visiblePointIdsFilePath"],
    base / "first_frame_visible.ply",
)
```

Per-frame PLY export can substantially increase disk usage. The compact views,
combined PLY and an explicitly downsampled inspection preview are always written.

## One image without sampling

```python
from extract_frame_point_cloud import extractFramePointCloud

view = extractFramePointCloud(
    "overlap_dataset_generation_deliverable/Datasets/Normalized/ETH3D/delivery_area/camera_4",
    frameNumber=25,
    outputDirectory="overlap_dataset_generation_deliverable/Outputs/delivery_area_frame_25",
)
```

This writes that frame's full visible-reference PLY, point IDs, overlay, manifest
and preview. For an in-memory point block, use
`PointCloudVisibility.determineViewablePoints(worldPoints, frameRecord, depthMeters)`.

## Sampling and visibility definitions

The overlap scorer uses **RoMa's deterministic ground-truth warp utilities** with
reference depth/poses. It does not load RoMa's learned image matcher or any model
weights. Scores measure conditional sampled image-area overlap, with explicit
coverage checks; they are not point-cloud IoU. See [method details](Docs/sampling_and_visibility.md).

Sampling is strict by default: consecutive selected frames must have a reliable
measured overlap within target +/- tolerance. Discrete frames and missing depth
may prevent a match. The sampler scans forward, including possible revisits,
and records achieved scores. It can return a short set; check `samplingStatus`
and `hasMultipleFrames` before inference. `requireTargetTolerance=False` opts into
the earlier closest-crossing policy and explicitly flags tolerance misses.

Cloud visibility uses full-resolution calibrated projection plus reference-depth
surface consistency. Points outside/behind the camera are excluded, depth holes
are unknown, and occluded points are excluded. Default consistency is
`abs(projectedZ-referenceZ) <= max(0.02 meters, 0.01*referenceZ)`.
These are configurable visibility tolerances, not an accuracy metric threshold.
All settings and source hashes are recorded; freeze them across experimental
conditions. The default combined view is the union supported by at least one
selected frame. `minVisibleFrameCount=2` explicitly requests multi-view support.

The default source is the independent `evaluationPointCloud`. Set
`sourceCloudKey="pointCloud"` to use the complete cleaned laser reference.
Both are already in the same scene coordinates as the camera poses. This stage
does not align or evaluate VGGT predictions.

## Datasets and formatter

- [Dataset download/setup instructions](Datasets/README.md).
- Local normalized index after conversion: `overlap_dataset_generation_deliverable/Datasets/Normalized/ETH3D/README.md`.
- Local raw source assets: `overlap_dataset_generation_deliverable/Datasets/Raw/ETH3D/`, including 30 source archives.
- [Formatting contract and provenance](Docs/eth3d_data_conversion.md).

Raw and normalized datasets are downloaded/generated locally, and are excluded
from Git. To set them up or resume completed matching inputs, run:

```bash
overlap_dataset_generation_deliverable/.venv/bin/python -m pip install -r overlap_dataset_generation_deliverable/requirements-formatting.txt
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/download_eth3d_training_scenes.py
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/convert_eth3d_many_view_datasets.py
```

The downloader/formatter safely skip completed matching inputs; a changed camera
choice or conversion requires a new output folder. Native COLMAP handles the
fisheye projection, and the converter outputs pinhole RGB/depth with the correct
half-pixel convention. Raw rig archives contain all four source cameras, while
only camera 4 is exported and indexed for this deliverable.

Run formatting and sampling in separate Python processes. On this Mac their
COLMAP/PyTorch wheels bundle distinct OpenMP runtimes. The provided drivers and
test wrapper preserve that boundary; no duplicate-runtime override is needed.

## Validation and layout

```bash
overlap_dataset_generation_deliverable/.venv/bin/python -m unittest discover -s overlap_dataset_generation_deliverable/Tests -t deliverable -v
```

See [validation results](Docs/validation.md) for analytic fixtures, package/path
checks and real-scene examples. `Helpers/` contains cohesive reusable classes;
root scripts are entry points; all tunables are explicit driver globals or API
arguments. Existing [naming](Docs/clean_code_structure_and_naming_conventions.md)
and [diagram](Docs/architecture_diagram_conventions.md) conventions are included.
Native vendored RoMa names are preserved for provenance.

After dataset setup, to recheck every local frame and existing generated view association, run
`overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/validate_deliverable.py`. Set its `VERIFY_ARCHIVE_HASHES` global
to true for an additional full read/check of all source archive hashes.

Driver configuration and relative API input/output paths are anchored to the
repository root. Inside dataset/result manifests, paths stay relative to their
documented owning folder; this keeps existing frame and point-cloud associations
portable without changing their provenance hashes. Markdown links are relative
to the containing document.

The downloader creates real local source files without relying on the previous
workspace. The older `CodeDeliverable`, other datasets and legacy methods remain
outside this final package for rollback. Recreate `.venv` on a fresh checkout.

## Research references

- [ETH3D dataset documentation](https://www.eth3d.net/documentation),
  [dataset downloads](https://www.eth3d.net/datasets).
- [RoMa official implementation](https://github.com/Parskatt/RoMa): pinned commit,
  function/file hashes and MIT license in `Vendor/RoMa/`.
- [plyfile memory-mapped PLY reader](https://python-plyfile.readthedocs.io/en/latest/usage.html).

Dataset attribution/terms remain those of ETH3D. Cite ETH3D and the reused RoMa
implementation when reporting the experiment. A source/reference cloud that is
visible to one sampled set can differ from another: define a common evaluation
region when comparing reconstruction quality and report coverage separately.
