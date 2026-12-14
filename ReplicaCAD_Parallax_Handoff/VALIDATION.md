# Packaged-example validation

Prepared on December 13, 2026, using Habitat-Sim 0.3.3 on Apple Silicon.

- Six unit tests pass: analytic camera/depth/parallax checks and a colored PLY
  round-trip with exact source-pixel correspondence.
- All 250 RGB-D frames are checked for image/depth dimensions and types, valid
  depth coverage, first-image consistency and camera pose inverses.
- Every per-frame and combined PLY is checked against its compressed XYZ/RGB
  arrays. Its points are independently recomputed from source depth/intrinsics/
  poses, and its colors checked against original RGB pixels.
- All combined clouds retain source frame indices and pixel coordinates.
- The validator checks the requested baselines, matched rotations,
  zero triangulation angle in rotation-only sets, and shared-visibility masks.
- Included source scene files match the pinned Git/LFS hashes.
- Starting-view, ten-image and point-cloud previews were visually inspected.

| Starting view | Starting-view samples visible across all 50 frames |
| --- | ---: |
| V02 | 63.6% |
| V05 | 67.4% |
| V13 | 57.2% |
| V24 | 68.1% |
| V34 | 60.3% |

These are capture/geometry checks. VGGT inference, alignment and reconstruction
accuracy evaluation have not been run. Point clouds are sampled rendered ground
truth, and combined clouds retain repeated observations rather than fusing them.

To repeat the automated checks:

```bash
python -m unittest discover -s Tests -v
python validate_examples.py
```
