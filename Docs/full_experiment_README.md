# Full experiment: four assigned Colab runs

This workflow is on branch `full-experiment`, based on `tony/vggt-inference` commit `1f1c071`. The original 25-set scripts and notebook remain available unchanged. This is a separate full-dataset entry point with the agreed fixed-anchor evaluation.

## Group roster: assign one notebook to each person

| Fixed part | Notebook | Anchors | Cases / joint forward passes | Input image paths | Group member |
| --- | --- | ---: | ---: | ---: | --- |
| 1 of 4 | [Part 1](../Colab/full_experiment_part_1_of_4_connor.ipynb) | 38 | 380 | 3,800 | Connor |
| 2 of 4 | [Part 2](../Colab/full_experiment_part_2_of_4_ayush.ipynb) | 37 | 370 | 3,700 | Ayush |
| 3 of 4 | [Part 3](../Colab/full_experiment_part_3_of_4_tony.ipynb) | 37 | 370 | 3,700 | Tony |
| 4 of 4 | [Part 4](../Colab/full_experiment_part_4_of_4_jack.ipynb) | 37 | 370 | 3,700 | Jack |
| Total | Four distinct notebooks | 149 | 1,490 | 14,900 | |

149 anchors cannot divide exactly by four. Sorted anchor IDs are distributed round-robin, spreading scene blocks across parts while keeping every anchor's ten conditions with one person. [assignments.json](../Inputs/FullExperiment/assignments.json) contains the complete frozen anchor/case list for every part and the original dataset manifest's SHA-256 and plan ID. Missing anchor numbers are intentional. Never repartition based on whichever folders happen to be downloaded.

**Rename a notebook to a group member's name if useful, but never change its `PART_ID`.** Each notebook displays its owner, part number, complete anchor list, and case count. The notebook owner names are preset to match the roster. Keep one active session per assigned part. Existing owner/configuration mismatches are rejected, but Drive filesystem checks are not a distributed locking service: two copies of the same owner's notebook must not run concurrently.

## Inputs: use the TWO existing archives

Upload or share access to:

- `experiment_parallax_518x392_rgb.zip` (RGB and original manifests).
- `experiment_parallax_518x392_ground_truth.zip` (selected anchor ground truth, cameras, manifests, and visibility masks).

The combined archive is not needed. Each teammate needs access to both separate ZIPs, possibly through Drive folder shortcuts. The two paths are editable at the top of each notebook. Default example location:

```text
MyDrive/VGGT/full_experiment/inputs/
  experiment_parallax_518x392_rgb.zip
  experiment_parallax_518x392_ground_truth.zip
```

The RGB ZIP has an enclosing `experiment_parallax_518x392_rgb/` folder; the GT ZIP has its metadata at the root. Its RGB-only manifest is intentionally reduced and records the original full manifest's hash as `sourceDatasetManifestSha256`. `prepare_full_experiment_data.py` normalizes both wrappers, verifies that source hash and the case metadata, and retains the full GT manifest as authoritative. It then extracts only the assigned anchors into one local dataset root. It verifies GT member checksums, the frozen dataset identity, and every RGB image against the source hashes in each anchor manifest. Rerunning reuses files only when their hashes still match. The source ZIPs are never changed.

The local layout is:

```text
/content/vggt_dataset/
  dataset_manifest.json
  Inputs/<assigned-anchor>/
    anchor_manifest.json
    reference/
      ground_truth.npz
      ground_truth.ply
      camera.npz
      valid_mask.npz
      depth/00.npz
    sets/set_00/ ... set_09/
      case_manifest.json
      cameras.npz
      anchor_visibility.npz
      rgb/00.png ... 09.png
```

Per-case ten-frame depth directories are not required. The two ZIPs, extracted assigned data, checkpoint, and working outputs all need local disk space. The notebook checks for a basic headroom allowance; inspect actual free space if Colab provides a small disk. It reads images from local disk rather than repeatedly through mounted Drive.

## Run your notebook

1. Open exactly your assigned notebook in Google Colab. Select **Runtime → Change runtime type → T4 GPU → Runtime Version 2026.07 (Python 3.12)**. If the version selector is unavailable, connect and use the command palette's **Change runtime version** command. Reconnect and rerun from the top after changing versions. Each teammate should select the same runtime version. Colab may require selecting it again in a new session.
2. Check your preset `OWNER_NAME` and set `RGB_ZIP_PATH` and `GROUND_TRUTH_ZIP_PATH`. Set `RESULTS_ROOT` if your Drive organization differs. Do not change the fixed part number.
3. Agree on `RUN_NAME` and use the same code revision and settings across all four notebooks. The code commit is printed. An existing checkout is reused rather than silently updated on resume. To test a later code revision, use a new checkout and result run directory. Keep the code fixed for the actual experiment.
4. Run setup and preflight. These validate all assigned inputs and targets before weights are loaded. The VGGT source revision and supporting package versions are pinned; Colab retains its CUDA-compatible Torch/torchvision. Runs record their actual Torch version, and merging rejects differing configurations.
5. Set `STAGE="inference"` on a GPU runtime. Recommended pilot: set `PILOT_ONLY=True` for one complete anchor (ten cases). Every case performs one joint ten-image forward pass and saves a checksum-verified raw anchor prediction and receipt to Drive. The GPU stage does not score predictions. No input reduction, image resizing, frame dropping, or CPU fallback is used to recover from GPU OOM. Failures are recorded and cause a non-success exit after the remaining cases have been attempted.
6. Once predictions are saved, switch **Runtime → Change runtime type → CPU**, keep Python 3.12, set `STAGE="evaluation"`, and rerun from the top with the same Drive paths, run name, owner, and pilot setting. Local files must be staged again. This stage does not download weights, load VGGT, or call CUDA; NumPy/Open3D perform evaluation on CPU. A pilot can then be inspected before setting `PILOT_ONLY=False` and returning to GPU for the remaining inference. Saved predictions and successful scores are reused.
7. The final cell runs only in the CPU stage. It exports a unique `part_N_of_4_results_full_part_<UTC timestamp>_<id>.zip` (or explicitly labeled `pilot` ZIP). It regenerates the report, rejects incomplete full-part exports, and verifies the copied ZIP's SHA-256, member CRCs, report, and case coverage on Drive. Share the exact printed path and check `packagedCaseCount` is 380 for part 1 or 370 for parts 2–4. Older smoke-run ZIPs remain separate. Raw predictions remain in your Drive folder. A full part still has a globally partial report until all four parts are merged.

Already completed the original combined notebook? Start directly with `STAGE="evaluation"` on CPU using the original run directory. The evaluation-only path retains the saved inference configuration and reuses successful metrics. It needs neither the original GPU nor checkpoint. Inference resume still requires the original code/configuration; new inference code must not silently overwrite an older run. These local notebook/script changes must be available on the repository branch Colab clones before using the updated workflow.

### Dependency-install failures on Python 3.13

The default Colab runtime may use Python 3.13. This experiment pins NumPy 1.26.4 and Open3D 0.19.0; NumPy 1.26.4 supports Python 3.9–3.12. Use the Python 3.12 runtime above instead of changing numeric-library versions separately for each teammate. [NumPy support](https://numpy.org/doc/stable/release/1.26.4-notes.html) and [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).

The notebook checks Python before Drive mounting or installation. Setup streams subprocess output with numbered stages, and requests binary wheels for the compiled numeric dependencies to avoid lengthy source-build attempts. `Code commit:` followed by a failure on the requirements-install line means the repository and VGGT install completed but supporting dependencies did not. Changing runtimes clears local `/content` files; Drive archives/results remain available after remounting. This does not validate GPU inference memory: complete the ten-case pilot afterward.

The full-experiment path uses the authors' image loader and pose decoder and keeps the previous published-geometry replacements. CUDA uses FP16 autocast consistently across runners; geometry heads retain the upstream model's behavior. CPU FP32 is available explicitly for local testing, but should not be mixed with the shared CUDA experiment.

## Evaluation protocol

### A fixed target across conditions

Each anchor has ten baseline conditions: 0, 1, 2.5, 5, 10, 20, 35, 50, 75, and 100 cm total translation. Frame 00 is identical across conditions. All ten RGB images are input jointly to VGGT, but only the predicted points associated with frame 00 are scored.

The ground-truth target is the dense cloud visible in that anchor image, not a merged multi-view cloud. It is moved from Habitat world coordinates into the anchor's CV camera coordinates using the saved reference camera. Exact `pixel_uv` provenance pairs every valid GT point with its predicted pixel; no nearest-neighbor matching is used. The cloud's pixel population must exactly match its validity mask, without duplicates. The target and anchor image must remain unchanged across all ten conditions.

### Two outputs, aligned separately

- **Primary:** `depth_camera`, unprojecting predicted frame-00 Z-depth with predicted cameras and intrinsics using VGGT's geometry helper.
- **Secondary:** `point_head`, the direct frame-00 world-point map.

Each gets one global similarity fit using valid anchor correspondences. The existing evaluator's seeded Open3D RANSAC initialization and five Umeyama refits on the best 80% are reused: seed 0, up to 100,000 RANSAC pairs, inlier distance 2% of the GT anchor diagonal. Alignment is only a global scale, rotation, and translation. The same transform is reused for all metrics and shared-region scores of that output. Alignment outliers remain in scoring; no confidence-based filtering or random metric subsampling is applied.

These are aligned geometric scores, not evidence that VGGT recovers metric scale or absolute pose. The method is informed by published components, but is our Replica/ReplicaCAD anchor experiment rather than a reproduction of an official VGGT benchmark.

### Retained metrics

| Metric | Units / interpretation |
| --- | --- |
| `pointMeanErrorCm` | Mean Euclidean error over corresponding anchor points, cm |
| `pointMedianErrorCm` | Median corresponding-point error, cm |
| `pointP90ErrorCm` | 90th percentile corresponding-point error, cm |
| `coverage` | Finite usable predictions / fixed GT target count |
| `depthAbsoluteRelativeError` | Supplementary depth AbsRel using the depth/camera fit's scale |
| `depthDeltaBelow125` | Supplementary fraction within a 1.25 ratio, strict inequality |

Depth metrics apply to `depth_camera` only and do not independently refit scale or add a depth shift. If any target predictions are invalid, coverage decreases and primary full-target point errors are null. `finitePointMeanErrorCm` is retained as a diagnostic; it must not be substituted for a primary full-coverage score. Alignment failures are explicit. The complete experiment merge fails until partial/failed cases are resolved or deliberately reported as incomplete.

### Fixed shared-region supplement

Each case's `anchor_visibility.npz/shared_mask` marks stride-8 starting-view samples visible in that case's ten frames. The reader intersects those masks across all ten conditions once per anchor. Grid `[r,c]` means anchor pixel `[v=8*r,u=8*c]`; masks are not interpolated and are not applied directly to later target-frame pixels. Shared point/depth scores use this same sampled subset at every baseline and reuse the full-anchor alignment. Empty shared regions produce null scores and a zero target count.

Chamfer, cloud completeness, voxel IoU, camera-pose errors, and all-frame depth errors are not headline metrics in this workflow. The old evaluator remains available for the original examples and other uses.

## Persistence and resuming

```text
<RESULTS_ROOT>/
  part_1_of_4/                  # analogous folders for parts 2-4
    run_manifest.json          # owner, assignments, configuration fingerprint, runtime
    progress.json
    inference_progress.json    # prediction coverage; separate from evaluation completion
    cases/<case-id>/
      anchor_prediction.npz
      prediction_receipt.json
      metrics.json
      failure.json             # only if a case needs attention
    report/
  part_1_of_4_results_full_part_<UTC timestamp>_<id>.zip
```

The raw prediction NPZ stores unfiltered frame-00 depth, direct points, confidences, pose encoding, decoded extrinsics and intrinsics. These are taken after joint ten-image inference and suffice to repeat the agreed evaluation without VGGT. Predictions for frames 01-09 are intentionally not saved, so these files cannot later support all-frame evaluation. Keeping only anchor outputs substantially reduces the original all-frame storage estimate; measure actual output sizes during the pilot.

Predictions are first written locally, copied to a temporary persistent filename, SHA-256 verified, and finalized before a receipt is written. Metrics are saved separately. A completed case is skipped only after checking input identity, evaluation target identity, configuration, prediction hash, and successful score status. If prediction bytes are corrupt, inference repairs that case. If only metrics are missing, existing predictions are rescored without a forward pass. Reuse the same `RUN_NAME`, owner, and settings after a runtime interruption. Checkpoint/source/dependency or input changes require a new run directory.

The run identity includes the dataset and assignment fingerprints, checkpoint SHA-256, implementation/source revision, precision, Torch/NumPy/Open3D versions, and alignment protocol. No fallback mixes differently configured results. One owner cannot accidentally resume another owner's part directory. These checks do not replace the team roster or enforce global exclusivity across unrelated private Drive folders.

## Merge all four parts

Have one person collect and extract the four small result packages into a common directory. They contain metrics, receipts, ownership/configuration, and plots, but no raw prediction arrays. Raw arrays stay with each runner for re-evaluation. A shared Drive results folder is convenient, but separate private Drive outputs also work if the four packages are collected afterward.

```bash
python merge_vggt_full_experiment.py \
  --part-roots /path/results/part_1_of_4 /path/results/part_2_of_4 \
               /path/results/part_3_of_4 /path/results/part_4_of_4 \
  --output-root Outputs/full_experiment_report
```

The merge rejects duplicate parts/cases, wrong assignments, altered anchor/baseline labels, different configurations, mismatched prediction receipts, missing outputs, and incomplete/failed experiments. `--allow-partial` generates an explicitly incomplete progress report only; do not present it as the final experiment.

Outputs:

- `metrics.json` and `metrics.csv`: both outputs for every case; JSON retains alignment matrices.
- `baseline_summary.csv`: equal weight per available anchor, with contributor counts for each metric.
- `anchor_paired_changes.csv`: per-anchor changes relative to that anchor's rotation-only condition. Positive improvement means reduced mean error.
- `baseline_curves.png`: error, paired improvement, and coverage against translation.
- `completion.json` and `results_summary.txt`: completeness, missing cases, and interpretation.

Means of per-anchor medians/p90 are explicitly labeled as averages of anchor statistics, not pooled point quantiles. Scene and collection IDs remain in per-case tables. No confidence intervals pretending that pixels or related anchors are independent are generated. Inspect contributor counts and missingness, especially in partial reports.

## Local commands and checks

```bash
python prepare_full_experiment_data.py \
  --rgb-archive /path/experiment_parallax_518x392_rgb.zip \
  --ground-truth-archive /path/experiment_parallax_518x392_ground_truth.zip \
  --dataset-root /path/staged_dataset --part 1

python run_vggt_full_experiment.py --dataset-root /path/staged_dataset \
  --output-root Outputs/full_experiment --part 1 --owner Alice --preflight

python run_vggt_full_experiment.py --dataset-root /path/staged_dataset \
  --output-root /path/persistent_results --part 1 --owner Alice \
  --checkpoint Models/vggt_1b.pt --inference-only

# Score saved GPU predictions on CPU, retaining their original identity (no checkpoint needed):
python run_vggt_full_experiment.py --dataset-root /path/staged_dataset \
  --output-root /path/persistent_results --part 1 --owner Alice \
  --evaluate-only

python export_vggt_full_experiment.py \
  --part-root /path/persistent_results/part_1_of_4 \
  --results-root /path/persistent_results

python -m unittest discover -s Tests -t . -v
```

`--evaluate-only` does not load VGGT or require a checkpoint. It reads the original inference identity from `run_manifest.json` and validates the dataset, assignment, protocol, alignment settings, NumPy/Open3D versions, owner, case identities, and prediction hashes. Its execution uses CPU regardless of the original inference device. The script can reuse completed metrics; remove only the intended `metrics.json` files if deliberately regenerating identical-protocol scores. Changing the evaluation protocol itself requires a new run identity. `--inference-only` writes `inference_progress.json`; `inferenceComplete` refers to predictions and does not claim that evaluation is complete. Omitting both mode flags retains the original combined behavior for existing callers.

Test coverage includes fixed assignment coverage, notebook syntax/part IDs, wrapper normalization for the two archive layouts, hash failures, mask intersection across conditions, known anchor transforms, invalid prediction coverage, scoring alignment outliers, verified resume/corruption repair, owner protection, and result merge checks. Local synthetic tests do not substitute for a real T4 pilot with the released weights; no full GPU experiment has been executed as part of this implementation.

Implementation validation: the regression suite ran 45 tests (44 passed, one optional YOLO dependency test skipped). All four notebooks passed notebook-schema and Python-syntax validation. Both actual uploaded archive layouts were extracted and checksum-verified for all four assignments, and preflight passed for all 1,490 cases. The macOS regression suite required execution outside the workspace sandbox because OpenMP subprocess imports require shared-memory access.
