"""One frozen dataset slice: official GPU reconstruction, then existing CPU scoring.

Run from the repository root: python -m Dust3r_baseline.run --help
"""

import argparse
import importlib.metadata
from pathlib import Path
import random
import sys
import time

import numpy as np

from Helpers.parallax_experiment_dataset import ParallaxExperimentDataset
from Dust3r_baseline.common import (
    ASSIGNMENTS, MODEL_ID, MODEL_REVISION, DUST3R_REVISION, CROCO_REVISION,
    check_upstream, claim, file_hash, fingerprint, load_prediction, read_json,
    save_prediction, selected_cases, source_hash, verified_prediction, versions, write_json,
)
from Dust3r_baseline.geometry import PROTOCOL, common_target, crop_description, image_transform, restore_original_grid

PAIR_GRAPH = "oneref-0"


def reconstruct(image_paths, model):
    """Thin wrapper around the official README recipe, without GT or filtering."""
    import torch
    import cv2
    from dust3r.utils.image import load_images
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    cv2.setRNGSeed(0)
    images = load_images([str(path) for path in image_paths], size=512, verbose=False)
    expected_shape = image_transform(518, 392)[1]
    if len(images) != 10 or any(tuple(image["img"].shape[-2:]) != expected_shape for image in images):
        raise ValueError("Expected ten images on the pinned upstream 512x384 model grid")
    pairs = make_pairs(images, scene_graph=PAIR_GRAPH, prefilter=None, symmetrize=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    output = inference(pairs, model, "cuda", batch_size=1, verbose=False)
    torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - started
    started = time.perf_counter()
    # The optimizer needs autograd; only the network's inference() is no_grad.
    with torch.enable_grad():
        scene = global_aligner(output, device="cuda", mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
        loss = float(scene.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01))
    torch.cuda.synchronize()
    alignment_seconds = time.perf_counter() - started
    if not np.isfinite(loss):
        raise ValueError("DUSt3R global optimization produced a non-finite loss")
    def array(tensor):
        return tensor.detach().float().cpu().numpy()
    with torch.no_grad():
        prediction = {
            "depth": array(scene.get_depthmaps()[0]),
            "world_points": array(scene.get_pts3d()[0]),
            "world_to_camera": np.linalg.inv(array(scene.get_im_poses()[0]))[:3],
            "intrinsics": array(scene.get_intrinsics()[0]),
            "depth_conf": array(scene.im_conf[0]),
        }
    timings = {"forwardSeconds": forward_seconds, "globalAlignmentSeconds": alignment_seconds,
               "reconstructionSeconds": forward_seconds + alignment_seconds,
               "peakGpuMemoryBytes": torch.cuda.max_memory_allocated(), "globalAlignmentLoss": loss,
               "directedPairCount": len(pairs)}
    return prediction, timings


def infer_part(dataset, output_root, part_id, owner, upstream_root, model_dir, max_anchors=None,
               reconstruct_fn=None, model=None):
    """Persist verified anchor predictions case by case. No GT scoring in this stage."""
    import torch
    if not torch.cuda.is_available() and reconstruct_fn is None:
        raise RuntimeError("Select a Colab GPU runtime for reconstruction")
    if not owner.strip():
        raise ValueError("Set an owner name")
    upstream_root = check_upstream(upstream_root)
    sys.path.insert(0, str(upstream_root))
    model_dir = Path(model_dir)
    part = dataset.assignments["parts"][str(part_id)]
    configuration = {
        "model": "DUSt3R", "modelId": MODEL_ID, "modelRevision": MODEL_REVISION,
        "dust3rRevision": DUST3R_REVISION, "crocoRevision": CROCO_REVISION,
        "checkpointSha256": file_hash(model_dir / "model.safetensors"),
        "modelConfigSha256": file_hash(model_dir / "config.json"),
        "datasetManifestSha256": dataset.manifestHash,
        "assignmentsSha256": fingerprint(dataset.assignments), "planId": dataset.manifest["planId"],
        "preprocessing": crop_description(), "implementationSha256": source_hash(), "versions": versions(),
        "networkPrecision": "float32_official_inference_no_amp", "pairGraph": PAIR_GRAPH, "symmetrizePairs": True,
        "pairBatchSize": 1, "optimizer": {"init": "mst", "niter": 300, "schedule": "cosine", "lr": 0.01},
        "seed": 0, "tf32": False, "confidenceFiltering": False, "knownCamerasOrDepth": False,
        "deviceName": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "synthetic-test",
    }
    manifest = {"part": part_id, "owner": owner, "caseIds": part["caseIds"], "anchorIds": part["anchorIds"],
                "configuration": configuration, "configurationHash": fingerprint(configuration)}
    part_root = Path(output_root) / f"part_{part_id}_of_4"
    claim(part_root / "run_manifest.json", manifest)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reconstruct_fn = reconstruct_fn or reconstruct
    selected = selected_cases(dataset, part_id, max_anchors)
    completed, failures = [], []
    for case_id in selected:
        case_root = part_root / "cases" / case_id
        identity = {"caseId": case_id, "configurationHash": manifest["configurationHash"],
                    "inputIdentity": dataset.caseInputIdentity(case_id)}
        try:
            if verified_prediction(case_root, identity) is None:
                if model is None:
                    from dust3r.model import AsymmetricCroCo3DStereo
                    model = AsymmetricCroCo3DStereo.from_pretrained(str(model_dir)).to("cuda").eval()
                prediction, timings = reconstruct_fn(dataset.readImagePaths(case_id), model)
                # Validate shape and coordinate adapter before declaring a prediction usable.
                restore_original_grid(prediction)
                save_prediction(case_root, prediction, identity, timings)
            completed.append(case_id)
            (case_root / "inference_failure.json").unlink(missing_ok=True)
            print(f"{case_id}: reconstruction checksum-verified on persistent storage", flush=True)
        except Exception as error:
            failure = {"caseId": case_id, "error": f"{type(error).__name__}: {error}"}
            failures.append(failure)
            write_json(case_root / "inference_failure.json", failure)
            print(f"{case_id}: FAILED: {error}", flush=True)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            progress = {"part": part_id, "owner": owner, "assignedCaseCount": len(part["caseIds"]),
                        "selectedCaseCount": len(selected), "verifiedPredictionCount": len(completed),
                        "maxAnchors": max_anchors, "failures": failures,
                        "inferenceComplete": len(completed) == len(part["caseIds"]) and not failures}
            write_json(part_root / "inference_progress.json", progress)
    return progress


def evaluate_part(dataset, output_root, part_id, owner, max_anchors=None, vggt_part_root=None):
    """CPU-only scoring; optionally rescore VGGT on exactly the same target pixels."""
    import open3d as o3d
    from Helpers.vggt_anchor_reconstruction_evaluator import VggtAnchorReconstructionEvaluator as Scorer
    from Dust3r_baseline.report import write_reports

    part_root = Path(output_root) / f"part_{part_id}_of_4"
    manifest = read_json(part_root / "run_manifest.json")
    part = dataset.assignments["parts"][str(part_id)]
    config = manifest["configuration"]
    if (manifest["owner"] != owner or manifest["part"] != part_id or manifest["caseIds"] != part["caseIds"]
            or manifest["configurationHash"] != fingerprint(config)
            or config["datasetManifestSha256"] != dataset.manifestHash
            or config["assignmentsSha256"] != fingerprint(dataset.assignments)
            or config["preprocessing"] != crop_description()):
        raise ValueError("DUSt3R manifest differs from the owner, assignment, inputs, or preprocessing")
    environment = {"numpyVersion": np.__version__, "open3dVersion": o3d.__version__}
    original = config["versions"]
    if original["numpy"] != np.__version__ or original["open3d"] != o3d.__version__:
        raise ValueError("Use the same pinned NumPy/Open3D versions for CPU evaluation")
    scipy_version = importlib.metadata.version("scipy")
    if original["scipy"] != scipy_version:
        raise ValueError("Use the same pinned SciPy version for pixel-coordinate interpolation")
    evaluation = {"protocol": PROTOCOL, "baseProtocol": Scorer.PROTOCOL_VERSION,
                  "alignment": Scorer.ALIGNMENT_SETTINGS, "preprocessing": crop_description(),
                  "implementationSha256": source_hash(), "scipyVersion": scipy_version, **environment}
    evaluation_hash = fingerprint(evaluation)
    evaluation_manifest = {"configuration": evaluation, "configurationHash": evaluation_hash,
                           "inferenceConfigurationHash": manifest["configurationHash"], "output": "depth_camera"}
    claim(part_root / "evaluation_manifest.json", evaluation_manifest)
    vggt_manifest = None
    if vggt_part_root is not None:
        vggt_part_root = Path(vggt_part_root)
        vggt_manifest = read_json(vggt_part_root / "run_manifest.json")
        reference = vggt_manifest["configuration"]
        if (vggt_manifest["part"] != part_id or vggt_manifest["caseIds"] != part["caseIds"]
                or vggt_manifest["configurationHash"] != fingerprint(reference)
                or reference["datasetManifestSha256"] != dataset.manifestHash
                or reference["assignmentsSha256"] != fingerprint(dataset.assignments)
                or reference["protocol"] != Scorer.PROTOCOL_VERSION
                or reference["alignment"] != Scorer.ALIGNMENT_SETTINGS
                or any(reference[key] != value for key, value in environment.items())):
            raise ValueError("VGGT reference has different inputs, assignment, numeric dependencies, or scoring protocol")
        reference_identity = {"configurationHash": vggt_manifest["configurationHash"],
                              "evaluationHash": evaluation_hash, "owner": vggt_manifest["owner"]}
        claim(part_root / "comparison/vggt_reference.json", reference_identity)

    selected = selected_cases(dataset, part_id, max_anchors)
    failures, completed, targets = [], [], {}
    for case_id in selected:
        case = dataset.cases[case_id]
        try:
            if case["anchorId"] not in targets:
                original_target = dataset.readAnchorTarget(case["anchorId"])
                targets[case["anchorId"]] = (original_target, common_target(original_target))
            original_target, target = targets[case["anchorId"]]
            input_identity = dataset.caseInputIdentity(case_id)
            models = [("DUSt3R", part_root, part_root, manifest)]
            if vggt_manifest is not None:
                models.append(("VGGT", vggt_part_root, part_root / "comparison/vggt", vggt_manifest))
            for model_name, source_root, result_root, source_manifest in models:
                case_root = source_root / "cases" / case_id
                prediction_identity = {"caseId": case_id, "configurationHash": source_manifest["configurationHash"],
                                       "inputIdentity": input_identity}
                if model_name == "VGGT":
                    prediction_identity["targetIdentity"] = original_target["identity"]
                receipt = verified_prediction(case_root, prediction_identity)
                if receipt is None:
                    raise ValueError(f"{model_name} raw prediction missing/corrupt for {case_id}; CPU scoring cannot repair inference. Use the original Drive part folder, not the small ZIP.")
                result_path = result_root / "cases" / case_id / "metrics.json"
                if model_name == "VGGT":
                    # Preserve reference provenance inside the small comparison package.
                    write_json(result_path.parent / "prediction_receipt.json", receipt)
                identity = {**prediction_identity, "targetIdentity": target["identity"], "evaluationHash": evaluation_hash}
                cached = read_json(result_path) if result_path.exists() else {}
                if (cached.get("identity") == identity and cached.get("predictionSha256") == receipt["sha256"]
                        and len(cached.get("rows", [])) == 1 and cached["rows"][0]["status"] == "ok"):
                    continue
                prediction = load_prediction(case_root)
                if model_name == "DUSt3R":
                    prediction = restore_original_grid(prediction)
                # Reuse the existing scorer unchanged. Its auxiliary point-head row
                # is discarded: DUSt3R's optimized points are not an independent head.
                row = Scorer.scoreAnchorPrediction(prediction, target)[0]
                row.update(caseId=case_id, anchorId=case["anchorId"], scene=case["scene"],
                           collection=case["collection"], baselineMeters=case["baselineMeters"], part=part_id,
                           owner=source_manifest["owner"], model=model_name, evaluationProtocol=PROTOCOL,
                           originalTargetPointCount=target["originalTargetPointCount"],
                           evaluationRegionFraction=len(target["points"]) / target["originalTargetPointCount"],
                           forwardSeconds=receipt["forwardSeconds"])
                for key in ("globalAlignmentSeconds", "reconstructionSeconds", "peakGpuMemoryBytes"):
                    row[key] = receipt.get(key)
                write_json(result_path, {"identity": identity, "predictionSha256": receipt["sha256"], "rows": [row]})
                if row["status"] != "ok":
                    raise ValueError(f"{model_name} evaluation status {row['status']}; inspect {result_path}")
            completed.append(case_id)
            (part_root / "cases" / case_id / "evaluation_failure.json").unlink(missing_ok=True)
            print(f"{case_id}: CPU evaluation verified", flush=True)
        except Exception as error:
            failure = {"caseId": case_id, "error": f"{type(error).__name__}: {error}"}
            failures.append(failure)
            write_json(part_root / "cases" / case_id / "evaluation_failure.json", failure)
            print(f"{case_id}: FAILED: {error}", flush=True)
        finally:
            progress = {"part": part_id, "owner": owner, "assignedCaseCount": len(part["caseIds"]),
                        "selectedCaseCount": len(selected), "completedThisInvocation": len(completed),
                        "maxAnchors": max_anchors, "failures": failures,
                        "complete": len(completed) == len(part["caseIds"]) and not failures}
            write_json(part_root / "progress.json", progress)
    write_reports(part_root, include_vggt=(part_root / "comparison/vggt_reference.json").exists())
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("preflight", "inference", "evaluation"))
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path, help="Separate persistent DUSt3R run directory")
    parser.add_argument("--part", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--owner", default="Connor")
    parser.add_argument("--max-anchors", type=int, help="Pilot: first N anchors of the same frozen slice")
    parser.add_argument("--dust3r-root", type=Path, default=Path("/content/dust3r"))
    parser.add_argument("--model-dir", type=Path, default=Path("/content/dust3r_model"))
    parser.add_argument("--vggt-part-root", type=Path, help="Original raw VGGT Drive part directory; rescore on common pixels")
    args = parser.parse_args()
    dataset = ParallaxExperimentDataset(args.dataset_root, ASSIGNMENTS)
    image_transform(dataset.manifest["width"], dataset.manifest["height"])
    if args.stage == "preflight":
        cases = selected_cases(dataset, args.part, args.max_anchors)
        for anchor in {dataset.cases[case]["anchorId"] for case in cases}:
            common_target(dataset.readAnchorTarget(anchor))
        for case in cases:
            dataset.caseInputIdentity(case)
            if args.vggt_part_root is not None and not (args.vggt_part_root / "cases" / case / "anchor_prediction.npz").is_file():
                raise FileNotFoundError(f"Missing raw VGGT prediction: {case}; point to the original Drive part directory")
        print(f"Preflight passed: part {args.part}/4, {len(cases)} selected cases", flush=True)
        return
    if args.stage == "inference":
        result = infer_part(dataset, args.output_root, args.part, args.owner, args.dust3r_root, args.model_dir, args.max_anchors)
    else:
        result = evaluate_part(dataset, args.output_root, args.part, args.owner, args.max_anchors, args.vggt_part_root)
    import json
    print(json.dumps(result, indent=2))
    if result["failures"]:
        raise SystemExit("Cases failed; inspect the recorded failures and rerun. Verified results are reused.")


if __name__ == "__main__":
    main()
