# Final deliverable validation — December 13, 2026

## Packaged data and paths

Validation used all five local normalized camera-4 streams, totaling **1,199 images**, plus their source datasets. All 30 source archives and materialized extractions were local files with no dataset symlinks to the previous workspace. Runtime references in generated results were checked to resolve inside this package. Git contains the code and [download/setup instructions](../Datasets/README.md); datasets and generated outputs are excluded. The checks and example links below describe the validated local run and require dataset setup/output generation on a fresh checkout.

Every normalized RGB/depth pair and frame-table entry was read and checked for identity, dimensions, depth type/validity, matrix inverses and local source references. Source archive sizes matched the download manifest. A separate full read of all 30 archives matched their recorded SHA-256 values; see `archive_integrity.json`. The earlier main validation JSON records archive-hash recomputation as false because that check was performed separately.

## Tests

**30 top-level tests passed**, including a subprocess wrapper that runs **nine native COLMAP conversion cases**. The subprocess preserves the documented native COLMAP/PyTorch OpenMP boundary on this Mac. Tests cover:

- Analytic overlap geometry and unknown-depth handling.
- Strict tolerance selection, unavailable targets, lookahead replay and approximate-mode compatibility.
- Occluded/front/behind/out-of-image/unknown points, pixel footprints and visibility thresholds.
- Union and minimum-two-view support, exact source IDs, native point/color preservation and chunk-size invariance.
- Empty visible views, source hash/coordinate rejection, memory limits, overwrite protection and atomic failure cleanup.
- Combined frame tables and the ability to move a dataset/result tree together without broken references.
- Repository-relative dataset/output paths for sampling and single-image extraction when launched from another working directory.
- ETH3D camera selection, calibration/rectification, meter-valued depth, exact timestamps, point-cloud transforms and pose rounding.

Logs: `test_results.txt`, `formatting_test_results.txt`. Environment: `environment_lock.txt`.

## Complete real-scene runs

All runs below used full camera streams, strict target tolerance **+/-0.03**, source `evaluationPointCloud`, reference visibility tolerance **max(0.02 m, 1% of depth)**, and combined support >=1 selected frame. Overlap uses the existing RoMa GT-geometry scorer with stride 4 and 5% relative-depth consistency.

| Dataset | Target | Selected frames | Combined visible source points | Achieved adjacent overlap range |
| --- | ---: | ---: | ---: | --- |
| ETH3D_delivery_area_camera_4 | 50% | 9 | 4,587,398 | 0.5107–0.5297 |
| ETH3D_delivery_area_camera_4 | 80% | 31 | 5,128,049 | 0.7866–0.8298 |
| ETH3D_electro_camera_4 | 80% | 41 | 15,784,303 | 0.7861–0.8294 |
| ETH3D_forest_camera_4 | 80% | 36 | 7,979,237 | 0.7780–0.8295 |
| ETH3D_playground_camera_4 | 80% | 45 | 7,669,563 | 0.7744–0.8294 |
| ETH3D_terrains_camera_4 | 80% | 21 | 4,091,328 | 0.7993–0.8299 |

Every selected adjacent pair satisfied the requested band. The first image has no incoming pair/overlap measurement. Results retain complete attempted-pair audits and each set’s source coverage.

The standalone single-image function was also run on Delivery Area frame 0, yielding **1,025,760** visible independent reference points and a materialized per-frame PLY.

## Association and reference checks

For every generated set and the single-image example:

- Dataset/index/selection/cloud hashes and selected source RGB/depth hashes matched.
- All frame and reference paths resolved inside the delivered folder.
- Combined PLY / source-ID / support-count lengths agreed.
- Every combined exported coordinate/color was compared to its original source record, in chunks.
- All per-frame IDs were checked for order, uniqueness, range and expected count.
- Per-frame classifications partitioned the source cloud.
- Combined visibility support counts summed to the per-frame association totals for the union policy.
- Up to 128 retained points per frame were reprojected and confirmed to satisfy the same reference-depth visibility rule.
- JavaScript syntax checks passed for all seven generated interactive previews.

Numeric report: `validation_results.json`; full-data log: `package_validation.log`; preview list: `preview_checks.txt`.

## Inspection entry points

- [80% Delivery Area frame/view table](../Outputs/delivery_area_overlap_80pct/sampled_frames.csv)
- [80% Delivery Area combined/per-frame preview](../Outputs/delivery_area_overlap_80pct/visible_reference/index.html)
- [50% Delivery Area preview](../Outputs/delivery_area_overlap_50pct/visible_reference/index.html)
- [Single-image preview](../Outputs/delivery_area_frame_000000/index.html)

The previews are explicitly downsampled for inspection. Full point references and exact associations are retained in PLY/NPY outputs. These checks validate sampling and reference preparation; VGGT inference, prediction alignment and reconstruction accuracy/completeness metrics are outside this deliverable.

Visibility/depth tolerances are configurable protocol defaults, not official ETH3D accuracy thresholds. Freeze them across compared conditions and use a common evaluation region when comparing reconstruction quality.
