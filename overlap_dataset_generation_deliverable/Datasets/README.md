# Download and prepare the ETH3D datasets

Git contains these instructions and the download/formatting code. Raw archives,
extracted source data, normalized datasets and sampling outputs are local files
excluded by `overlap_dataset_generation_deliverable/.gitignore`. Existing downloads on this machine remain
in place; there is no need to download them again. A fresh clone starts with this
README and creates the remaining dataset folders when the scripts run.

## Setup from the repository root

Use Python 3.10+ and create a separate environment (validation used Python 3.14.7).
Raw plus normalized data occupied about **32 GB** in the validated setup; allow
additional free space for extraction and sampled point-cloud outputs.

```bash
python3 -m venv overlap_dataset_generation_deliverable/.venv
overlap_dataset_generation_deliverable/.venv/bin/python -m pip install -r overlap_dataset_generation_deliverable/requirements-formatting.txt
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/download_eth3d_training_scenes.py
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/convert_eth3d_many_view_datasets.py
```

The formatting requirements include the sampling dependencies, py7zr for archive
extraction and native pycolmap for the supplied camera models. Keep downloading,
formatting and sampling as separate commands/processes, as shown here.

The downloader processes the five training scenes below. It fetches six official
archives per scene, extracts each into its own folder, and records URLs, SHA-256,
sizes and extraction checks in the local `download_manifest.json`.

| Scene | Formatted camera | Expected frames |
| --- | ---: | ---: |
| delivery_area | 4 | 237 |
| electro | 4 | 300 |
| forest | 4 | 257 |
| playground | 4 | 240 |
| terrains | 4 | 165 |
| Total | | 1,199 |

Completed downloads with matching manifest/size checks are reused on rerun.
An interrupted archive transfer is downloaded again; completed matching scene
conversions are skipped. Do not edit downloaded inputs in place. A different
formatting configuration requires a new output directory.

## Official sources

Source: [ETH3D dataset downloads](https://www.eth3d.net/datasets), low-resolution
many-view training scenes. See also [ETH3D format documentation](https://www.eth3d.net/documentation).
The downloader constructs each official URL with this pattern:

```text
https://www.eth3d.net/data/<scene><suffix>.7z
```

| Suffix | Source contents used or retained |
| --- | --- |
| `_rig` | Original rig images, calibration and poses |
| `_rig_undistorted` | Undistorted images, pinhole calibration and poses |
| `_rig_depth` | Reference depth for original camera views |
| `_rig_scan_eval` | Independent rig evaluation laser scans |
| `_rig_occlusion` | Official occlusion data, retained as raw inputs |
| `_scan_clean` | Complete cleaned independent laser scans |

For example, the original Delivery Area archive is
[delivery_area_rig.7z](https://www.eth3d.net/data/delivery_area_rig.7z).
The scripts retain the complete four-camera source archives and export only
physical camera 4 into the normalized datasets. ETH3D's attribution and terms
apply to the downloaded assets; cite ETH3D when reporting results.

## Generated local layout

All paths below start at the repository root:

```text
overlap_dataset_generation_deliverable/Datasets/
  README.md                         # Only this dataset file is tracked in Git.
  Raw/ETH3D/
    Archives/                       # 30 official .7z files
    Extracted/                      # One subfolder per archive stem
    download_manifest.json
  Normalized/ETH3D/
    README.md                       # Generated per-scene frame-table index
    catalog.json
    <scene>/
      scene.json
      point_cloud/                  # Clean and evaluation independent references
      camera_4/
        dataset.json
        frames.jsonl                # Canonical per-frame records
        frames.csv                  # Same records in a readable table
        rgb/
        depth/
        point_cloud/
        source_metadata/
```

Each frame has its number, timestamps, camera intrinsics/extrinsics, RGB and
meter-valued reference depth. The formatter also creates cleaned and evaluation
scene clouds from independent laser scans; it does not reconstruct these clouds
from the input depths. For geometry, field and path conventions, see the
[formatting contract](../Docs/eth3d_data_conversion.md).

## Sample frames and verify the setup

```bash
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/sample_eth3d_frames.py
overlap_dataset_generation_deliverable/.venv/bin/python overlap_dataset_generation_deliverable/validate_deliverable.py
```

The sampler defaults to Delivery Area at target overlap 0.8. Edit its grouped
globals or use the API in the [main README](../README.md). Samples and visible
reference clouds are written under `overlap_dataset_generation_deliverable/Outputs/`, also ignored by Git.
The validator checks every downloaded/formatted frame and any existing sampled
outputs; it does not require all of the historical example outputs to exist.

The small geometry/conversion test fixtures do not require downloading datasets:

```bash
overlap_dataset_generation_deliverable/.venv/bin/python -m unittest discover -s overlap_dataset_generation_deliverable/Tests -t deliverable -v
```
