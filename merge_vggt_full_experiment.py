"""Validate and combine the four disjoint result parts without rerunning inference."""

import argparse
import hashlib
import json
from pathlib import Path

from Helpers.vggt_anchor_metric_report import VggtAnchorMetricReport
from Helpers.vggt_anchor_reconstruction_evaluator import VggtAnchorReconstructionEvaluator

ASSIGNMENTS_PATH = Path(__file__).resolve().parent / "Inputs" / "FullExperiment" / "assignments.json"


def mergeExperimentParts(partRoots, outputRoot, allowPartial=False, assignmentsPath=ASSIGNMENTS_PATH):
    assignments = json.loads(Path(assignmentsPath).read_text())
    rows, seenParts, seenCases = [], set(), set()
    configurationHash = None
    for root in map(Path, partRoots):
        manifest = json.loads((root / "run_manifest.json").read_text())
        actualConfigurationHash = hashlib.sha256(json.dumps(manifest["configuration"], sort_keys=True).encode()).hexdigest()
        if actualConfigurationHash != manifest["configurationHash"] or manifest["configuration"]["protocol"] != VggtAnchorReconstructionEvaluator.PROTOCOL_VERSION:
            raise ValueError("Invalid or unsupported result configuration")
        partId = str(manifest["part"])
        if partId in seenParts:
            raise ValueError(f"Duplicate part {partId}; do not merge two copies of one runner's results")
        seenParts.add(partId)
        if manifest["configuration"]["datasetManifestSha256"] != assignments["datasetManifestSha256"] or manifest["configuration"]["planId"] != assignments["planId"]:
            raise ValueError("Results are from a different dataset")
        if configurationHash is not None and configurationHash != manifest["configurationHash"]:
            raise ValueError("Part configurations differ (code, checkpoint, dependencies, or protocol)")
        configurationHash = manifest["configurationHash"]
        expected = set(assignments["parts"][partId]["caseIds"])
        if set(manifest["caseIds"]) != expected:
            raise ValueError(f"Part {partId} has changed assignments")
        for path in sorted((root / "cases").glob("*/metrics.json")):
            result = json.loads(path.read_text())
            caseId = result["identity"]["caseId"]
            if caseId not in expected or caseId in seenCases or path.parent.name != caseId:
                raise ValueError(f"Duplicate or wrongly assigned case: {caseId}")
            if result["identity"]["configurationHash"] != configurationHash:
                raise ValueError(f"Case configuration differs: {caseId}")
            receipt = json.loads((path.parent / "prediction_receipt.json").read_text())
            if receipt["identity"] != result["identity"] or receipt["sha256"] != result["predictionSha256"]:
                raise ValueError(f"Prediction/metric receipt mismatch: {caseId}")
            if {row["output"] for row in result["rows"]} != {"depth_camera", "point_head"} or len(result["rows"]) != 2:
                raise ValueError(f"Missing or duplicate output scores: {caseId}")
            if any(row["caseId"] != caseId or row["part"] != int(partId) for row in result["rows"]):
                raise ValueError(f"Score identity mismatch: {caseId}")
            anchorId, condition = caseId.rsplit("_set_", 1)
            if any(row["anchorId"] != anchorId or row["baselineMeters"] != assignments["baselineLevelsMeters"][int(condition)] for row in result["rows"]):
                raise ValueError(f"Anchor/baseline mismatch: {caseId}")
            seenCases.add(caseId)
            rows.extend(result["rows"])
    allCases = {caseId for part in assignments["parts"].values() for caseId in part["caseIds"]}
    missing = sorted(allCases - seenCases)
    failed = [row for row in rows if row["status"] != "ok"]
    if not allowPartial and (seenParts != {"1", "2", "3", "4"} or missing or failed):
        raise ValueError(f"Incomplete experiment: parts={sorted(seenParts)}, missing cases={len(missing)}, failed rows={len(failed)}. Use --allow-partial only for a labeled progress report.")
    return VggtAnchorMetricReport.writeReport(rows, Path(outputRoot), len(allCases), missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-roots", required=True, nargs="+", type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(mergeExperimentParts(args.part_roots, args.output_root, args.allow_partial), indent=2))
