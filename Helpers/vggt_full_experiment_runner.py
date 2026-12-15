"""Run/resume one frozen assignment, persisting frame-00 predictions before evaluation."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np
import open3d as o3d
import torch
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from Helpers.parallax_experiment_dataset import ParallaxExperimentDataset
from Helpers.vggt_anchor_reconstruction_evaluator import VggtAnchorReconstructionEvaluator
from Helpers.vggt_frame_batch_inference_runner import VggtFrameBatchInferenceRunner


class VggtFullExperimentRunner:
    VGGT_REVISION = "a288dd0f14786c93483e45524328726ab7b1b4ce"

    @staticmethod
    def writeJson(path: Path, payload: dict | list) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        partial.replace(path)

    @staticmethod
    def configuration(dataset, checkpointPath, device, precision, codeRevision) -> dict:
        repository = Path(__file__).resolve().parents[1]
        implementation = hashlib.sha256()
        for path in sorted((repository / "Helpers").glob("*.py")):
            implementation.update(path.name.encode() + path.read_bytes())
        return {
            "datasetManifestSha256": dataset.manifestHash, "planId": dataset.manifest["planId"],
            "assignmentsSha256": hashlib.sha256(json.dumps(dataset.assignments, sort_keys=True).encode()).hexdigest(),
            "protocol": VggtAnchorReconstructionEvaluator.PROTOCOL_VERSION,
            "alignment": VggtAnchorReconstructionEvaluator.ALIGNMENT_SETTINGS,
            "vggtRevision": VggtFullExperimentRunner.VGGT_REVISION,
            "checkpointSha256": dataset.fileHash(checkpointPath),
            "precision": precision, "deviceType": device, "codeRevision": codeRevision,
            "implementationSha256": implementation.hexdigest(), "open3dVersion": o3d.__version__,
            "torchVersion": torch.__version__, "numpyVersion": np.__version__,
            "predictionStorage": "unfiltered_frame_00_raw_outputs_after_joint_ten_image_forward",
        }

    @staticmethod
    def runPart(datasetRoot, assignmentsPath, outputRoot, localWorkRoot, checkpointPath, partId, owner,
                device="cuda", precision="float16", maxAnchors=None, evaluateOnly=False, model=None, codeRevision=None,
                inferenceOnly=False) -> dict:
        if evaluateOnly and inferenceOnly:
            raise ValueError("Choose inference-only or evaluate-only, not both")
        if not owner.strip():
            raise ValueError("Set an owner name so the part assignment is explicit")
        if (device, precision) not in (("cuda", "float16"), ("cpu", "float32")):
            raise ValueError("Use CUDA float16 for the shared experiment, or explicit CPU float32 for testing")
        dataset = ParallaxExperimentDataset(datasetRoot, assignmentsPath)
        part = dataset.assignments["parts"][str(partId)]
        if maxAnchors is not None and maxAnchors < 1:
            raise ValueError("maxAnchors must be positive")
        anchorIds = part["anchorIds"][:maxAnchors]
        partRoot = Path(outputRoot) / f"part_{partId}_of_4"
        partRoot.mkdir(parents=True, exist_ok=True)
        manifestPath = partRoot / "run_manifest.json"
        if evaluateOnly:
            # Prediction identity stays tied to its original inference environment.
            # CPU evaluation needs neither those weights nor a CUDA runtime.
            previous = json.loads(manifestPath.read_text())
            configuration = previous["configuration"]
            evaluationChecks = {
                "datasetManifestSha256": dataset.manifestHash, "planId": dataset.manifest["planId"],
                "assignmentsSha256": hashlib.sha256(json.dumps(dataset.assignments, sort_keys=True).encode()).hexdigest(),
                "protocol": VggtAnchorReconstructionEvaluator.PROTOCOL_VERSION,
                "alignment": VggtAnchorReconstructionEvaluator.ALIGNMENT_SETTINGS,
                "numpyVersion": np.__version__, "open3dVersion": o3d.__version__,
            }
            if any(configuration.get(key) != value for key, value in evaluationChecks.items()):
                raise ValueError("CPU evaluation dataset, protocol, or numeric dependencies differ from the saved run")
        elif codeRevision is None:
            codeRevision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).resolve().parents[1]).strip()
        if not evaluateOnly:
            configuration = VggtFullExperimentRunner.configuration(dataset, checkpointPath, device, precision, codeRevision)
        configurationHash = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
        runManifest = {
            "part": partId, "owner": owner, "configuration": configuration, "configurationHash": configurationHash,
            "anchorIds": part["anchorIds"], "caseIds": part["caseIds"], "pythonVersion": platform.python_version(),
            "deviceName": torch.cuda.get_device_name() if not evaluateOnly and device == "cuda" and torch.cuda.is_available() else "CPU",
        }
        if manifestPath.exists():
            previous = json.loads(manifestPath.read_text())
            if previous["part"] != partId or previous["owner"] != owner or previous["configurationHash"] != configurationHash or previous["caseIds"] != part["caseIds"]:
                raise ValueError("Part is claimed by a different owner/configuration; use the same settings or a new output run directory")
        else:
            VggtFullExperimentRunner.writeJson(manifestPath, runManifest)
        if not evaluateOnly and device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select a Colab GPU runtime")
        dtype = torch.float16 if precision == "float16" else torch.float32
        completed = []
        predictions = []
        failures = []
        usesCuda = device == "cuda" and not evaluateOnly
        progressPath = partRoot / ("inference_progress.json" if inferenceOnly else "progress.json")
        print(f"OWNER {owner} | PART {partId}/4 | {len(part['anchorIds'])} anchors | {len(part['caseIds'])} assigned cases", flush=True)
        for anchorId in anchorIds:
            target = dataset.readAnchorTarget(anchorId)
            for caseId in part["caseIds"]:
                case = dataset.cases[caseId]
                if case["anchorId"] != anchorId:
                    continue
                caseRoot = partRoot / "cases" / caseId
                identity = {"caseId": caseId, "configurationHash": configurationHash, "inputIdentity": dataset.caseInputIdentity(caseId), "targetIdentity": target["identity"]}
                predictionPath = caseRoot / "anchor_prediction.npz"
                receiptPath = caseRoot / "prediction_receipt.json"
                outputs = images = extrinsics = intrinsics = None
                try:
                    receipt = json.loads(receiptPath.read_text()) if receiptPath.exists() else None
                    if receipt is not None and receipt["identity"] != identity:
                        raise ValueError("Saved prediction belongs to different inputs/configuration")
                    verifiedPrediction = receipt is not None and predictionPath.is_file() and dataset.fileHash(predictionPath) == receipt["sha256"]
                    if not verifiedPrediction:
                        if evaluateOnly:
                            raise ValueError("Missing or corrupt persisted prediction; rerun inference to repair it")
                        if model is None:
                            model = VggtFrameBatchInferenceRunner.loadVggtModel(str(checkpointPath), "facebook/VGGT-1B", torch.device(device))
                        torch.manual_seed(0)
                        np.random.seed(0)
                        images = load_and_preprocess_images([str(path) for path in dataset.readImagePaths(caseId)], mode="crop")
                        if tuple(images.shape) != (10, 3, target["height"], target["width"]):
                            raise ValueError("VGGT preprocessing changed the native pixel grid")
                        if device == "cuda":
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                        startedAt = time.perf_counter()
                        with torch.no_grad(), torch.autocast("cuda", dtype=dtype) if device == "cuda" else nullcontext():
                            outputs = model(images.to(device=device, dtype=torch.float32))
                        if device == "cuda":
                            torch.cuda.synchronize()
                        forwardSeconds = time.perf_counter() - startedAt
                        extrinsics, intrinsics = pose_encoding_to_extri_intri(outputs["pose_enc"].float(), image_size_hw=(target["height"], target["width"]))
                        prediction = {
                            "depth": outputs["depth"][0, 0, ..., 0].detach().float().cpu().numpy(),
                            "depth_conf": outputs["depth_conf"][0, 0].detach().float().cpu().numpy(),
                            "world_points": outputs["world_points"][0, 0].detach().float().cpu().numpy(),
                            "world_points_conf": outputs["world_points_conf"][0, 0].detach().float().cpu().numpy(),
                            "pose_enc": outputs["pose_enc"][0, 0].detach().float().cpu().numpy(),
                            "world_to_camera": extrinsics[0, 0].detach().float().cpu().numpy(),
                            "intrinsics": intrinsics[0, 0].detach().float().cpu().numpy(),
                        }
                        outputs = images = extrinsics = intrinsics = None
                        localPath = Path(localWorkRoot) / f"part_{partId}" / f"{caseId}.npz"
                        localPath.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(localPath, **prediction)
                        caseRoot.mkdir(parents=True, exist_ok=True)
                        partial = predictionPath.with_name(predictionPath.name + ".partial")
                        shutil.copyfile(localPath, partial)
                        digest = dataset.fileHash(localPath)
                        if dataset.fileHash(partial) != digest:
                            raise IOError("Persistent prediction copy failed verification")
                        partial.replace(predictionPath)
                        localPath.unlink()
                        receipt = {"identity": identity, "sha256": digest, "forwardSeconds": forwardSeconds}
                        VggtFullExperimentRunner.writeJson(receiptPath, receipt)
                    predictions.append(caseId)
                    if inferenceOnly:
                        print(f"{caseId}: prediction verified on persistent storage; evaluation deferred to CPU", flush=True)
                        continue
                    resultPath = caseRoot / "metrics.json"
                    if resultPath.exists():
                        previous = json.loads(resultPath.read_text())
                        if previous.get("identity") == identity and previous.get("predictionSha256") == receipt["sha256"] and all(row["status"] == "ok" for row in previous.get("rows", [])) and len(previous.get("rows", [])) == 2:
                            completed.append(caseId)
                            (caseRoot / "failure.json").unlink(missing_ok=True)
                            print(f"{caseId}: verified and already scored", flush=True)
                            continue
                    with np.load(predictionPath, allow_pickle=False) as archive:
                        prediction = {key: archive[key] for key in archive.files}
                    rows = VggtAnchorReconstructionEvaluator.scoreAnchorPrediction(prediction, target)
                    for row in rows:
                        row.update(caseId=caseId, anchorId=anchorId, scene=case["scene"], collection=case["collection"], baselineMeters=case["baselineMeters"], part=partId, owner=owner, forwardSeconds=receipt["forwardSeconds"])
                    VggtFullExperimentRunner.writeJson(resultPath, {"identity": identity, "predictionSha256": receipt["sha256"], "rows": rows})
                    if all(row["status"] == "ok" for row in rows):
                        completed.append(caseId)
                        (caseRoot / "failure.json").unlink(missing_ok=True)
                    else:
                        failures.append({"caseId": caseId, "error": "Incomplete prediction coverage or alignment failure; inspect metrics.json"})
                    print(f"{caseId}: " + ", ".join(f"{row['output']}={row['status']}" for row in rows), flush=True)
                except Exception as error:
                    failures.append({"caseId": caseId, "error": f"{type(error).__name__}: {error}"})
                    VggtFullExperimentRunner.writeJson(caseRoot / "failure.json", failures[-1])
                    print(f"{caseId}: FAILED: {error}", flush=True)
                finally:
                    outputs = images = extrinsics = intrinsics = None
                    if usesCuda:
                        torch.cuda.empty_cache()
                    progress = {"part": partId, "owner": owner, "assignedCaseCount": len(part["caseIds"]), "completedThisInvocation": len(completed), "verifiedPredictionCount": len(predictions), "inferenceOnly": inferenceOnly, "failures": failures, "pilotMaxAnchors": maxAnchors}
                    VggtFullExperimentRunner.writeJson(progressPath, progress)
        progress["inferenceComplete"] = len(predictions) == len(part["caseIds"]) and not failures
        progress["complete"] = not inferenceOnly and len(completed) == len(part["caseIds"]) and not failures
        VggtFullExperimentRunner.writeJson(progressPath, progress)
        return progress
