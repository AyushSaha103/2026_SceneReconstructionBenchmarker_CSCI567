# Method and data flow

## Public pipeline

`sample_eth3d_frames.sampleEth3dFrames(dataset, targetOverlap, ...)` builds one
`RomaDepthOverlapScorer`, one `PointCloudVisibility` and one
`SelectedFramePointCloudExtractor`, then invokes
`Eth3dFrameSampler.sampleFramesWithPointCloudViews`.

The scene name resolves through the packaged catalog to one camera-4 dataset.
The sampler scans chronological frames, computes reference-depth overlap with
the current selected anchor, and selects the first reliable tolerance hit.
The default strict mode keeps scanning after a missed crossing because overlap
can increase on revisits. It does not force the last endpoint into a set. The
optional approximate mode retains the older first-crossing/bracketing/replay
policy. Every attempted comparison remains in `selection/pair_scores.jsonl`.

Direction A to B uses `inverse(cameraToWorld_B) @ cameraToWorld_A` and the pinned
RoMa `get_gt_warp` utility. Invalid source depth is excluded. Valid source depth
with missing target evidence is unknown; points projected outside or behind B
are non-shared. The score is shared / assessable source area. Each direction
needs >=30% valid source depth and >=80% assessable valid depth by default. The
pair uses the minimum directional score. Insufficient coverage gives null, not
zero. RoMa's excluded border is unknown evidence, and its projection epsilon is
retained. The regular reference-depth grid stride defaults to four pixels.

The 5% relative-depth threshold controls overlap correspondence consistency.
It is independent of the target-overlap tolerance (default +/-0.03) and the
point-cloud visibility tolerances below.

## Per-image point visibility

For a known cloud point, transform by the frame's world-to-camera matrix, then
project by K. A supported point must have positive camera z, lie in the image
and agree with valid reference optical-z depth. The normalized pixel centers are
integers, with half-open footprints `[-0.5,width-0.5)` / `[-0.5,height-0.5)`.
Nearest sampling is `floor(coordinate+0.5)`; this tie rule is explicit.

The surface-consistency condition is:

```text
abs(pointCameraZ - referenceDepth) <= max(absoluteToleranceMeters,
                                        relativeTolerance * referenceDepth)
```

The initial configurable protocol defaults are 0.02 meters and 0.01 relative.
These account for depth rasterization/calibration approximation; they are not
claimed to be official ETH3D reconstruction metric thresholds. Do not tune them
separately to improve results for each overlap condition. Evaluate sensitivity
separately and freeze a shared policy before final experiments.

Classes are mutually exclusive: outside/behind camera, unknown depth, occluded,
depth disagreement (point significantly in front of the measured surface),
visible, and invalid source point. A frustum-only point is never assumed visible.
Zero/nonfinite depth is unknown. There is no depth filling or neighborhood search
that could spread foreground visibility across an edge.

`PointCloudVisibility.determineViewablePoints` is the public in-memory
single-image function. `extractFramePointCloud` writes a single-image cloud.
The same classification runs over every selected image in the combined pipeline.

## Outputs and point identity

The exact source cloud hash plus source PLY row number identifies a point.
Per-frame index arrays are sorted uint64 source IDs. Combined IDs are sorted
uint64, and uint32 support counts correspond one-to-one to combined PLY rows.
Native source XYZ and available RGB are preserved without alignment, voxel
filtering or merging duplicates. The default combined view is a union; a minimum
support >1 is an explicitly different policy and does not change the per-frame
visibility definitions. The preview shows the combined reference policy, with
a per-frame filter on those preview points. Exact per-frame views can include
additional points when minimum support exceeds one.

The extractor memory-maps the PLY and processes 250,000-point blocks by default.
Selected depth maps are loaded once within an explicit 1 GiB budget (sufficient
for the packaged camera-4 streams). Per-frame ID streams are appended on disk;
they are finalized as standard memory-mappable NPY arrays. No full
N_points x N_frames matrix is allocated. The only point/frame matrix is a small
inspection-preview sample. Optional per-frame PLYs are materialized sequentially
from finalized IDs to avoid excessive open files or duplicate coordinates by
default. Output PLY counts are finalized after streaming.

Dataset, frame-index, selection, source cloud, selected depth and RGB hashes
are retained in the visibility manifest. Source cloud mutation during extraction
fails. Pipeline outputs are staged and published only after both sampling and
visibility succeed; a failed cloud stage cannot leave an apparently complete
selected set. Existing outputs are protected.

## Coordinate frame and evaluation scope

The merged independent clouds and reference camera poses are already registered
to `eth3d_scene_world`. Visibility preserves that world frame. A later VGGT output
needs its own scale/pose alignment before comparison; this code does not perform
inference, ICP, ATE or reconstruction accuracy/completeness metrics.

The default cloud is the released rig-wide evaluation subset, further restricted
by the selected camera/images' actual depth support. A clean-cloud run has a
different source-point universe and hash. Do not intersect ID sets from different
source clouds. Across overlap conditions using the same cloud, a common supported
point-ID intersection or a fixed predeclared ROI can define a shared quality
evaluation region. Report individual and common coverage as well, and apply a
consistent visibility/ROI policy to predicted points before metrics.

## Limitations

The reference depths inherit calibration, resampling and scan imperfections.
Missing reference depth can conservatively exclude visible surfaces. Points near
depth discontinuities are sensitive to pixel rounding and thresholds, which the
provided overlays expose. The 3D preview is deliberately downsampled and is for
inspection; quantitative associations use the full source cloud and reference
resolution. No claim is made that every surface physically visible in RGB has
reference scan/depth support.
