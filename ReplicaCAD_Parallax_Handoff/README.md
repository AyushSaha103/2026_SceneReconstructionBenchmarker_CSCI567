# ReplicaCAD parallax examples for the team

Five frozen starting views from the revised 36-view selection, rendered at total
camera translations of **0, 0.25, 0.50, 0.75 and 1.00 meter**. Every condition has
**10 RGB images**, metric depth, exact camera parameters, and colored
ground-truth point clouds: **25 sets / 250 RGB-D frames** in total.

These are **ReplicaCAD baked-lighting** examples from five furniture arrangements
of the same apartment. The broader original Replica scene experiment is separate.
The point clouds here are calculated from simulator depth, not predicted by VGGT.

## Browse the examples

Open **[Examples/index.html](Examples/index.html)** in a browser. It links every
ten-image contact sheet, 3D cloud preview and downloadable colored PLY.
[Starting-view overview](Examples/starting_views.jpg).

| View | Layout | Included composition |
| --- | --- | --- |
| V02 | `Baked_sc0_staging_00` | Foreground plant/cabinet, kitchen and TV wall |
| V05 | `Baked_sc0_staging_10` | Foreground table, seating and staircase |
| V13 | `Baked_sc1_staging_10` | Kitchen counter and passage with deeper surfaces |
| V24 | `Baked_sc2_staging_10` | Sofa, shelving, table and TV area |
| V34 | `Baked_sc3_staging_20` | Foreground table, sofa, TV, shelving and stairs |

All five are exact camera poses from revision 2, chosen after checking that they
support the longer one-meter path. `selected_starting_views.json` stores the
poses, source IDs and preflight measurements. `StartingViews/` preserves their
original PNGs and camera files.

## What changes between conditions?

For frame `i` from 0 through 9:

```text
fraction = i / 9
position = initial_position + fraction * total_baseline * initial_horizontal_right
yaw      = initial_yaw + fraction * 10 degrees
pitch    = each saved starting view's fixed pitch
roll     = 0
```

The first view, orientation sequence, scene geometry, intrinsics and lighting
are matched across all five baseline levels. Zero translation is rotation-only.
At one meter total travel, adjacent cameras are about **11.1 cm** apart.
The path is straight, not an orbit aimed at one object. Resolution is **518 x 392**,
horizontal field of view is **70 degrees**, and camera height is 1.5 m above
the sampled floor. Physics is enabled to load furniture but never stepped.

## Files

```text
sample_config.py                 # Baselines, dimensions, strides, paths
selected_starting_views.json      # Frozen camera choices
download_scenes.py                # Restore/verify the five source layouts
reproduce_examples.py            # Render the frozen sweeps and export clouds
validate_examples.py             # Offline checks; no Habitat import needed
Helpers/                         # Rendering, geometry, downloads and PLY export
Tests/                           # Analytic geometry and PLY correspondence tests
Inputs/ReplicaCAD/               # Only five layouts + shared furniture (~24 MB)
StartingViews/                   # Original selected starting images/cameras
Examples/
  index.html
  experiment_manifest.json
  sampling_summary.csv
  V02/
    reference/                   # Starting RGB, depth, camera and GT PLY
    shared_reference_mask.npz
    shared_reference_points.ply
    view_manifest.json
    baseline_0000mm/
      rgb/00.png ... 09.png
      depth/00.npz ... 09.npz
      cameras.npz
      point_clouds/00.ply ... 09.ply
      ground_truth_merged.ply
      ground_truth_points.npz
      reference_visibility_masks.npz
      manifest.json
      contact_sheet.jpg
      point_cloud_preview.png
    baseline_0250mm/ ... baseline_1000mm/
  V05/ ... V34/
```

The Python environment, full candidate pools, Git history, unrelated videos,
model weights and original Replica assets are excluded from this folder.

## Inspect or validate without a renderer

Create an environment with Python 3.9+ and install `requirements.txt`, then run:

```bash
python -m pip install -r requirements.txt
python validate_examples.py
python -m unittest discover -s Tests -v
```

Open PLY files in a point-cloud application such as MeshLab or CloudCompare.
`point_cloud_preview.png` is a static inspection figure. Its axes are relative to
the first camera, with fixed plot bounds across conditions; the actual PLY files
remain in Habitat world coordinates.

Read arrays with NumPy:

```python
import numpy as np

depth = np.load("Examples/V02/baseline_1000mm/depth/00.npz")["depth"]
cameras = np.load("Examples/V02/baseline_1000mm/cameras.npz")
cloud = np.load("Examples/V02/baseline_1000mm/ground_truth_points.npz")
points = cloud["points"]          # (N, 3), float32, world XYZ in meters
colors = cloud["colors"]          # (N, 3), uint8 RGB
source_frame = cloud["source_frame"]  # Which of the ten input frames
pixel_uv = cloud["pixel_uv"]      # Original source pixel [column, row]
```

## Reproduce the rendering

The tested renderer stack is **Habitat-Sim 0.3.3 with Bullet, Python 3.9, NumPy
1.26**. From this folder on macOS:

```bash
conda env create --prefix ./.conda --file environment.yml
conda activate ./.conda
```

On a Linux GPU machine without a display, add the headless variant:

```bash
conda install --prefix ./.conda -c aihabitat -c conda-forge headless
```

Edit **`OUTPUT_DIR` in `sample_config.py`** to a fresh directory, then run:

```bash
python reproduce_examples.py
```

Existing output directories are preserved. Included assets let rendering run
without fetching the dataset again. If assets were omitted from your checkout,
`python download_scenes.py` restores just these five layouts and verifies their
source hashes. Rendering needs OpenGL graphics access on macOS or EGL/OpenGL on a
headless Linux system. Numerical/texture differences between GPUs are possible;
the exact saved camera poses define the experiment.

## Depth, clouds and visibility conventions

- Depth is **float32 optical-axis Z in meters**, not diagonal ray distance.
  Zero marks invalid pixels. NPZ compression is lossless.
- `camera_to_world_cv` has shape `(10, 4, 4)`: camera axes are right/down/forward.
  `world_to_camera_cv` contains its inverses. Habitat world coordinates are
  right-handed with +Y up. The intrinsics matrix K uses pixel-center coordinates.
- Unprojection is `X_camera = depth[v,u] * inv(K) @ [u,v,1]`, followed by the
  camera-to-world transform.
- PLYs sample every **fourth pixel** in each direction by default. Full-resolution
  depth is included, so denser clouds can be generated by changing the stride.
- The combined cloud **concatenates all ten per-frame clouds**. It retains
  duplicate observations; it is not a fused mesh or a complete hidden-surface model.
- Starting-view visibility is sampled every fourth pixel. A reprojected point
  must agree with target depth within **0.03 m + 1% of projected depth**.
  `reference_visibility_masks.npz["masks"]` has shape `(10, 98, 130)`.
- `shared_reference_mask.npz["mask"]` identifies starting-view samples visible
  in all frames of all five baseline conditions. Grid cell `[r,c]` corresponds
  to original pixel `[v=4*r,u=4*c]`. The shared PLY contains those GT points.
- These sampled checks have boundary/discretization uncertainty. They are not
  yet the planned per-prediction VGGT membership labels.

For later VGGT evaluation, keep all ten frames in each set, propagate image
preprocessing into GT/masks/intrinsics, and use one global scale/pose alignment
per reconstruction. Raw VGGT coordinates should not be assumed to be meters.

## Add this folder to the group repository

This folder is intended to be copied into the group repository as one directory.
`Examples/` and the five small scene asset subsets are intentionally tracked;
`.conda/`, caches and environments are ignored. No GitHub upload is performed by
these scripts. Dataset attribution and its original license are included in
[DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) and `Inputs/ReplicaCAD/LICENSE.txt`.

The prepared folder is about **330 MB** with no individual file larger than
**4.5 MB**. Add it through Git from a local clone of the group repository; it has
over 1,000 small files, so a Git client is more convenient than the website's
file-upload interface. `SHA256SUMS.txt` records hashes of the delivered files.
On macOS, run `shasum -a 256 -c SHA256SUMS.txt` from this directory to verify a
transferred copy; on Linux use `sha256sum -c SHA256SUMS.txt`.
