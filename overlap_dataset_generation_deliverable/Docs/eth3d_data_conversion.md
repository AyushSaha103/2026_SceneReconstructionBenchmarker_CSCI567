# ETH3D data setup and formatting contract

The download/format pipeline prepares the five public low-resolution many-view
training scenes locally, with one normalized camera per scene (physical camera 4):

| Scene | Frames |
| --- | ---: |
| delivery_area | 237 |
| electro | 300 |
| forest | 257 |
| playground | 240 |
| terrains | 165 |
| Total | 1,199 |

See [download/setup instructions](../Datasets/README.md) for commands from the
repository root. Git tracks those instructions and the code; downloaded sources,
normalized datasets and sampled outputs are ignored and remain on your machine.

After setup, `overlap_dataset_generation_deliverable/Datasets/Raw/ETH3D/` contains 30 source archives,
materialized extractions and a download manifest with original URLs, locally
computed SHA-256, file sizes, member counts and extraction checks. No external
workspace folder is needed. The raw archives contain the complete four-camera
rig; only camera 4 is exported/indexed for sampling.

`overlap_dataset_generation_deliverable/convert_eth3d_many_view_datasets.py` reads COLMAP-format original/undistorted
calibration using pycolmap, then writes the common schema. To try a different
formatting configuration, use a new `OUTPUT_DIRECTORY`; completed matching
scenes are skipped and mismatched/incomplete outputs cause a clear error.

## Layout and frame fields

```text
overlap_dataset_generation_deliverable/Datasets/Normalized/ETH3D/
  catalog.json
  <scene>/
    scene.json
    point_cloud/scene_independent_clean.ply
    point_cloud/scene_independent_eval.ply
    source_metadata/
    camera_4/
      dataset.json
      frames.jsonl
      frames.csv
      rgb/<frameNumber>.png
      depth/<frameNumber>.npy
      point_cloud/                   # same scene reference
      source_metadata/
```

One record per source RGB frame retains frame number, exact timestampNs,
timestampSeconds, elapsedSeconds, physical camera ID, original image/calibration
IDs, dimensions, K, camera-to-world, world-to-camera, normalized RGB/depth paths,
pose/depth association, valid depth fraction, eligibility and reasons, and cloud
references. Matrices in CSV are JSON-encoded; `frames.jsonl` is the canonical
index. Treat nanosecond columns as text when importing into spreadsheet software
that rounds large integer timestamps.

Frame numbers are chronological within the chosen camera, not COLMAP's unordered
image IDs. TimestampNs preserves integer precision; floating seconds are a
convenience, and elapsed seconds use integer timestamp differences.

All normalized depths are float32 NPY arrays of optical z in meters. Zero means
missing measurement. Coordinate axes are optical x right, y down, z forward.
Source paths for RGB/depth are provenance. Runtime media paths are relative to
the camera dataset. `sourceDirectory` is relative to its manifest's folder, and
each cloud's `sourceScans[].filePath` is relative to that source directory.

## Geometry conversion

Original depth files have `.png` names but contain little-endian float32 dumps,
with infinity for missing depth. They already store meters, so no TUM depth
scaling is applied. Depth matches the original distorted images. The original
camera model is THIN_PRISM_FISHEYE and the supplied undistorted camera is PINHOLE.

For each output pixel, the adapter queries the pinhole ray at `(u+0.5,v+0.5)` in
COLMAP coordinates and projects it through the original camera with pycolmap.
It subtracts 0.5 before nearest OpenCV depth remapping. The exported K also has
0.5 subtracted from cx/cy to match the public integer-center contract. The RoMa
boundary adds 0.5 back after stride scaling. No distortion formula is reimplemented.

Undistortion has identity camera rotation, so optical z is unchanged. Provided
original/undistorted poses must agree within max absolute matrix difference 1e-5,
allowing text rounding (observed around 1.5e-7); discrepancies are recorded per
frame and larger changes fail. Extrinsics are read as world-to-camera and fully
inverted for camera-to-world. No axis flip, pose interpolation or fitted alignment
is applied to ETH3D. Original grayscale intensities are repeated into RGB
containers; no color is inferred.

Depth timestamps identify the associated RGB view's capture time, not the laser
scan acquisition time. Missing depth keeps the frame record with an eligibility
reason instead of synthesizing data.

## Scene references

The clean PLY preserves all cleaned independent laser points and available
colors; the evaluation PLY preserves the official rig-specific evaluation subset.
Native scan-to-world MLMatrix44 transforms are applied once while streaming
merged PLYs. No reference points are reconstructed from input depths or voxel
downsampled. Source transforms/counts are preserved in manifests. PCL camera
elements/normals are omitted. Local camera/scene copies may share inodes; treat
these inputs as read-only.

The primary `pointCloud` and `independentPointCloud` identify the cleaned laser
reference. `evaluationPointCloud` identifies the rig subset. The visibility stage
defaults to the latter, then tests support using the selected single-camera set.

## Reuse references

- [ETH3D format documentation](https://www.eth3d.net/documentation).
- [ETH3D ground-truth creator](https://github.com/ETH3D/dataset-pipeline/blob/master/src/exe/ground_truth_creator.cc).
- [ETH3D COLMAP import conventions](https://github.com/ETH3D/dataset-pipeline/blob/master/src/io/colmap_model.cc).
- [COLMAP camera coordinate convention](https://github.com/colmap/colmap/blob/main/src/colmap/sensor/models.h).

Conversion and sampling are separate processes to keep native COLMAP and PyTorch
OpenMP runtimes isolated on this Mac. The native conversion tests use the same
process separation. The tested dependency versions are in `environment_lock.txt`.
