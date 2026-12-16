# DUSt3R baseline: one slice, comparable to VGGT

This experiment reconstructs **one existing quarter of the dataset**, using the official DUSt3R model and global optimizer. The supplied notebook is fixed to **part 1: Connor, 38 anchors, 380 cases, ten images per case**. It does not launch the other three slices. A pilot processes the first anchor's ten parallax conditions before the full slice.

The goal is to compare the effect of camera translation on **frame-00 depth-derived reconstruction**, using the same images, ground truth, error definitions, alignment settings, and anchor weighting as the VGGT experiment. No training or re-rendering is needed.

All new implementation lives here. The existing VGGT notebooks, helpers, results, and merger are unchanged. DUSt3R reconstruction results have a separate run directory. The optional VGGT rescoring writes new comparison files here; it never alters the original VGGT run.

## What is reused

| Existing implementation | Use in this experiment |
| --- | --- |
| Official DUSt3R `load_images`, `make_pairs`, `inference` | Image preprocessing and network predictions |
| Official `global_aligner`, `PointCloudOptimizer`, `compute_global_alignment` | Multi-image reconstruction; no custom optimizer |
| `prepare_full_experiment_data.py` | Verify/extract the existing separate RGB and GT ZIPs for the same frozen assignment |
| `Helpers/parallax_experiment_dataset.py` | Case lists, input hashes, anchor GT, valid pixels, and shared-region intersection |
| `VggtAnchorReconstructionEvaluator.scoreAnchorPrediction` | Existing seeded similarity alignment and point/depth/coverage metrics |
| `VggtAnchorMetricReport.writeTable` | CSV serialization |
| `export_vggt_full_experiment.exportResultPackage` | Timestamped, checksum/CRC/content-verified small ZIP export |

DUSt3R's released visual-localization evaluation measures camera localization, a different task. We use its published **reconstruction** implementation and our existing fixed-anchor **evaluation** so the reported metrics answer the same question as VGGT. We do not implement or train a new reconstruction model.

Sources: [official repository and inference recipe](https://github.com/naver/dust3r#usage), [official optimizer](https://github.com/naver/dust3r/tree/main/dust3r/cloud_opt), [official image loader](https://github.com/naver/dust3r/blob/main/dust3r/utils/image.py).

## Run in Colab

### 1. Make the new code available

Push this folder on the repository's `experiment-baseline` branch, then open:

[Open the part-1 notebook in Colab](https://colab.research.google.com/github/AyushSaha103/2026_SceneReconstructionBenchmarker_CSCI567/blob/experiment-baseline/Dust3r_baseline/dust3r_part_1_colab.ipynb)

Opening a saved older Drive copy does not update its cells. A new runtime is the simplest way to obtain newly pushed source: setup deliberately reuses an existing checkout instead of silently updating code mid-experiment. Keep one active session per output part.

### 2. Set paths and start with the pilot

Choose a **GPU runtime** and the same **Python 3.12 / Runtime Version 2026.07** used for the existing experiment. Setup preserves Colab's CUDA-compatible Torch/torchvision, pins the numeric libraries, and does not compile custom CUDA extensions.

Edit the notebook's first code cell:

```python
STAGE = "inference"
PILOT_ONLY = True
PART_ID = 1
OWNER_NAME = "Connor"
RUN_NAME = "dust3r_part1_oneref_v1"
```

Set `RGB_ZIP_PATH`, `GROUND_TRUTH_ZIP_PATH`, `RESULTS_ROOT`, and `VGGT_PART_ROOT` to your actual Drive paths. Example:

```python
RESULTS_ROOT = Path("/content/drive/MyDrive/CSCI 567/FinalProject/results") / RUN_NAME
VGGT_PART_ROOT = Path("/content/drive/MyDrive/CSCI 567/FinalProject/results/anchor_eval_v1/part_1_of_4")
```

**The reference must be the original VGGT Drive folder containing `cases/*/anchor_prediction.npz`.** The downloaded small score ZIP intentionally does not contain those arrays. We must rescore VGGT on the common crop; the original aggregate scores cannot be adjusted to a new region. No new VGGT inference is needed when those raw arrays exist.

Run all cells. The notebook checks the selected reference files before downloading DUSt3R weights. It stages only the assigned dataset slice using the existing extractor. Both archives are needed for checksum verification/preflight, but GT, known camera poses, and known intrinsics are **never supplied to DUSt3R reconstruction**.

The GPU stage performs official network inference and global reconstruction optimization, then immediately persists each finished anchor prediction to Drive with a SHA-256 receipt. It does **not** run GT scoring. `forwardSeconds` and optimization time are printed in the final CPU tables. Stage logs are streamed into the cell and saved under `RESULTS_ROOT/logs/`; errors include the final log lines rather than just `CalledProcessError`.

### 3. Evaluate and inspect the pilot on CPU

After GPU reconstruction finishes:

1. Switch **Runtime → Change runtime type → CPU**. Keep Python 3.12. This clears local `/content` files; Drive results persist.
2. Set `STAGE = "evaluation"`, keep `PILOT_ONLY = True` and all run/path settings unchanged, and rerun from the top.
3. Setup restages data and installs scoring utilities. It does **not** download DUSt3R/VGGT weights, load either network, or run global reconstruction optimization.
4. The CPU stage scores saved DUSt3R reconstructions, rescores saved VGGT predictions on the same target pixels, generates paired plots, and exports a uniquely named pilot ZIP.

Inspect coverage, errors, failure records, coordinate consistency, and the two models' curves. A baseline implementation passing synthetic tests is not evidence that the actual pretrained model fits the T4; this pilot measures real memory/time and reconstruction behavior, including the zero-translation condition.

### 4. Finish this one slice

Set `PILOT_ONLY = False`, select GPU, set `STAGE = "inference"`, and rerun. The ten verified pilot reconstructions are reused; it reconstructs the remaining 370 cases. Do not change source, model, dependencies, or reconstruction settings between pilot and full inference. A changed configuration requires a new `RUN_NAME`.

Then switch back to CPU, set `STAGE = "evaluation"`, keep `PILOT_ONLY = False`, and rerun. Verified successful CPU scores are reused. Expect:

- `inference_progress.json`: `verifiedPredictionCount: 380`, `inferenceComplete: true`.
- `progress.json`: `completedThisInvocation: 380`, `complete: true`, no failures.
- `report/metrics.json`: **380 DUSt3R rows**, one `depth_camera` output per case.
- `comparison/report/metrics.json`: **760 paired rows**, one row per model per case, if both models succeed on every case.
- `comparison/report/completion.json`: `matchedSuccessfulCaseCount: 380`, `complete: true`.

Here `complete` means this **one frozen slice**, not the full 1,490-case experiment. Pilot exports are labeled `pilot`; full exports refuse incomplete/failed score coverage. A full comparison export also requires all reference scores.

## Reconstruction settings and provenance

The recipe reuses the official DUSt3R pipeline, with its built-in reference-image pairing instead of the usage example's complete graph:

- Model: `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`.
- Model revision: `61c57447d7b0adc8a1a30b2b0adec7a8935aa2a3`; download only `config.json` and `model.safetensors`.
- DUSt3R source: `4c24a6ebf04809f2cfe59915e51779c8984aaa40`.
- CroCo submodule: `d7de0705845239092414480bd829228723bf20de`.
- Official size-512 preprocessing, all ten images, `scene_graph="oneref-0"` with symmetrization: frame 00 is paired with each of frames 01–09 in both directions, giving **18 directed pairs**, pair batch size 1. Frames 01–09 are not paired with one another.
- Official FP32 inference without added AMP; global optimization on GPU, MST initialization, 300 iterations, cosine learning-rate schedule, learning rate 0.01.
- Seed 0, TF32 disabled. No GT initialization, confidence-based evaluation filtering, mesh export, TSDF, sky masking, or depth cleanup.

Upstream confidence weighting inside global optimization is retained; only evaluation-time confidence filtering is disabled. The optional compiled RoPE CUDA kernel is not installed: upstream's PyTorch fallback keeps setup simple but may be slower. Measure the pilot before budgeting a full slice.

The default run name is now `dust3r_part1_oneref_v1`. Use this new directory for reference-image pairing; do not reuse the previous `dust3r_part1_v1` all-pairs output directory. The existing identity checks reject mixed configurations. This reduces pair evaluations from 90 to 18; overall runtime and accuracy still need a pilot measurement.

The manifest records source/config/weight hashes, dataset and assignment identity, versions, GPU name, and reconstruction settings. The pinned upstream checkout is checked for the expected revision and tracked changes. Resume rejects changed ownership/settings/input identity, including a different GPU class; choose the same accelerator when continuing a run so its timing records remain consistent. Checksummed corrupt predictions are reconstructed on the next GPU pass; CPU evaluation reports missing/corrupt arrays and never silently invokes a network.

Only **optimized frame-00** depth, points, confidence, pose, and intrinsics are retained after reconstruction. All ten images influence that reconstruction, but frames 01–09 and raw pairwise predictions are not retained. Re-running global optimization with different settings would require inference again. To minimize implementation/storage, inference and optimization stay together on GPU; only GT evaluation moves to CPU.

The DUSt3R code/checkpoints have upstream noncommercial licensing and dataset notices; see the [official license/checkpoint information](https://github.com/naver/dust3r#license).

## How the comparison stays meaningful

### The common pixel region

VGGT's existing prediction grid is **518×392**. The official DUSt3R loader resizes those inputs to **512×387**, then crops to **512×384**, removing one row at the top and two at the bottom of the resized image. Simply comparing array indices would evaluate different scene points.

`geometry.py` records this exact resize/crop as a pixel-center transform. At each original GT pixel, it samples the corresponding DUSt3R depth/points bilinearly and transforms the predicted intrinsics back to original-image coordinates. It **does not interpolate GT**, select pixels by prediction confidence, or extrapolate outside the crop. Only original pixels whose sample centers lie inside the model grid are retained. This is **199,692 of 203,056** pixels before applying each anchor's GT validity mask.

Both DUSt3R and VGGT are evaluated on that same fixed subset, with the original shared-region stride-8 samples intersected with it. The subset is constant across all ten conditions of an anchor and independent of either prediction's quality. NaN/invalid predictions inside the subset still reduce coverage under the original evaluator's rules. A distinct protocol ID, `anchor_pixel_correspondence_v1_dust3r_common_crop_v1`, prevents treating these scores as the original full-grid scores.

**Use the newly rescored VGGT comparison rows when drawing model-comparison plots.** Original full-grid VGGT CSV values may differ slightly and should not be overlaid as if the evaluation pixels were identical.

### Metrics and outputs

Metric names and the case-level `{"identity": ..., "predictionSha256": ..., "rows": [...]}` layout match the VGGT score schema. Rows retain case/anchor/scene/collection/baseline/owner fields and add `model`, `evaluationProtocol`, evaluation-region counts, and reconstruction timing fields.

The primary comparison is `output="depth_camera"` for **both** models. DUSt3R's optimized points are derived from its optimized depth/cameras, so they are not presented as an independent `point_head`. The unchanged scorer computes both internal outputs; the wrapper retains only the depth-camera row. The VGGT direct-point-head results remain in the original run but are outside this minimal comparison.

The shared evaluator supplies:

- Mean, median, P90, and finite-point mean errors in centimeters after the same seeded RANSAC and trimmed similarity fit.
- Full-target and shared-region prediction coverage.
- Shared-region mean, median, and P90 point errors, using the full-target alignment.
- Depth AbsRel and delta-below-1.25 accuracy, including shared-region scores, using the fitted similarity scale.
- Alignment scale and transform. This is a similarity-aligned geometry comparison, not an absolute-scale benchmark.

The report computes same-anchor improvement versus its zero-translation condition and averages anchors equally at each baseline. Model comparison curves use the **same successful case IDs**. All unavailable/failed cases are listed in completion records, and per-metric contributor counts accompany means; do not hide differences in coverage or treat a partial comparison as full. No pixel-level confidence intervals are invented. Averages of per-anchor medians/P90s are not pooled pixel quantiles.

### Timing

`forwardSeconds` for DUSt3R times the **official pairwise inference function across all 18 directed pairs**, including its CPU result transfers, with CUDA synchronization. It excludes loading/preprocessing, global optimization, saving, and GT scoring. `globalAlignmentSeconds` includes optimizer construction/initialization and its 300 iterations. `reconstructionSeconds` is the sum of those two; extraction and disk time are excluded. `peakGpuMemoryBytes` records peak allocated CUDA memory during that reconstruction.

VGGT retains its original forward timing; optimization/total-reconstruction fields are null because they were not recorded. Its timer includes a different transfer boundary, so these are labeled stage timings rather than a rigorously matched latency benchmark. Use matching hardware and separately instrument equivalent end-to-end boundaries before making paper claims about speed or dollars. No paid compute cost is measured automatically.

## Output locations

```text
<RESULTS_ROOT>/
  logs/inference_<UTC>.log
  logs/evaluation_<UTC>.log
  part_1_of_4/
    run_manifest.json
    evaluation_manifest.json
    inference_progress.json
    progress.json
    cases/<case-id>/
      anchor_prediction.npz       # optimized DUSt3R frame 00, native model grid
      prediction_receipt.json    # hash, input/config identity, timings
      metrics.json               # one DUSt3R depth_camera row, common pixel region
      inference_failure.json     # only while that stage has a failure
      evaluation_failure.json
    report/
      metrics.json / metrics.csv
      baseline_summary.csv
      anchor_paired_changes.csv
      baseline_curves.png        # six DUSt3R panels
      completion.json
    comparison/
      vggt_reference.json
      vggt/cases/<case-id>/
        metrics.json             # VGGT rescored on identical pixels
        prediction_receipt.json
      report/
        metrics.json / metrics.csv
        baseline_summary.csv
        anchor_paired_changes.csv
        baseline_curves.png      # VGGT and DUSt3R curves together
        completion.json
  part_1_of_4_results_<pilot|full_part>_<UTC>_<id>.zip
```

The small ZIP contains score/provenance/report files, including comparison outputs; raw `.npz` predictions stay on Drive. Do not feed this single-output DUSt3R package to the original two-head four-part VGGT merger. It has its own report entry point below.

## Code map

| File | Responsibility |
| --- | --- |
| `dust3r_part_1_colab.ipynb` | GPU/CPU stages, Drive mount, pinned setup, verified data staging, pilot/full controls, logs, report/export |
| `run.py` | CLI, official inference/optimizer calls, frame-00 extraction, stage progress, existing-scorer calls, reference VGGT validation/rescoring |
| `geometry.py` | Pixel-center resize/crop transform, common GT target subset, restoration of predicted maps/intrinsics |
| `common.py` | Pinned revisions, versions/source fingerprints, assignment selection, JSON claims, checksummed prediction save/load/resume |
| `report.py` | Existing CSV writer, aggregation, paired model checks, six-panel curves, completeness records, existing verified exporter |
| `requirements.txt` | Existing VGGT evaluator requirements plus the small headless DUSt3R runtime dependencies; no demo/training stack |
| `tests/test_baseline.py` | Known geometry, interpolation/GT mask correctness, integrity/owner checks, synthetic inference/resume/CPU evaluation/report/export, optional real-upstream loader/optimizer tests |

## CLI equivalents

Run from the repository root in the pinned environment. Use the existing extractor first:

```bash
python prepare_full_experiment_data.py --rgb-archive /path/rgb.zip \
  --ground-truth-archive /path/ground_truth.zip --dataset-root /path/dataset --part 1

python -m Dust3r_baseline.run --stage preflight --dataset-root /path/dataset \
  --output-root /path/drive/dust3r_part1_oneref_v1 --part 1 --owner Connor \
  --max-anchors 1 --vggt-part-root /path/drive/anchor_eval_v1/part_1_of_4

python -m Dust3r_baseline.run --stage inference --dataset-root /path/dataset \
  --output-root /path/drive/dust3r_part1_oneref_v1 --part 1 --owner Connor \
  --max-anchors 1 --dust3r-root /path/pinned/dust3r --model-dir /path/pinned/model

# On CPU: no upstream source/model/checkpoint arguments needed.
python -m Dust3r_baseline.run --stage evaluation --dataset-root /path/dataset \
  --output-root /path/drive/dust3r_part1_oneref_v1 --part 1 --owner Connor \
  --max-anchors 1 --vggt-part-root /path/drive/anchor_eval_v1/part_1_of_4

python -m Dust3r_baseline.report --part-root /path/drive/dust3r_part1_oneref_v1/part_1_of_4 \
  --export --allow-incomplete-part
```

Remove `--max-anchors 1` for the full selected slice and remove `--allow-incomplete-part` for its final export. `--vggt-part-root` can be omitted from CLI evaluation to score DUSt3R alone, but that does not produce a model comparison. The notebook intentionally requires the VGGT reference. Other part IDs are supported by the CLI for later work, not run automatically.

## Validation

```bash
OMP_NUM_THREADS=1 python -m unittest Dust3r_baseline.tests.test_baseline -v

# Also exercise the pinned real loader and optimizer with synthetic data:
DUST3R_SOURCE=/path/pinned/dust3r OMP_NUM_THREADS=1 \
  python -m unittest Dust3r_baseline.tests.test_baseline -v
```

Install `requirements.txt` and the pinned VGGT utility package first. The optional upstream test needs the DUSt3R recursive checkout on disk; it adds that source to the Python path itself. Tests do not download weights or allocate a GPU. They validate known geometry, actual upstream image preprocessing, the real inference API with a tiny randomly initialized network, and a real CPU global-optimization step on small synthetic pair predictions. The end-to-end pipeline test supplies synthetic reconstructed arrays to exercise resume, CPU scoring without weights/CUDA, matching model targets, plots, and verified ZIP export. Notebook schema/code-cell syntax are also checked separately during development.

Real pretrained GPU inference and full-slice runtime/accuracy still need the Colab pilot. There is no measured DUSt3R result or speedup claim until that run completes.
