"""Reuse existing CSV/export helpers; plot matched models without VGGT's two-head assumptions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Helpers.vggt_anchor_metric_report import VggtAnchorMetricReport
from Dust3r_baseline.common import read_json, write_json
from Dust3r_baseline.geometry import PROTOCOL

METRICS = (
    "pointMeanErrorCm", "pointMedianErrorCm", "pointP90ErrorCm", "coverage",
    "sharedPointMeanErrorCm", "sharedPointMedianErrorCm", "sharedPointP90ErrorCm", "sharedCoverage",
    "depthAbsoluteRelativeError", "depthDeltaBelow125", "sharedDepthAbsoluteRelativeError",
    "sharedDepthDeltaBelow125", "pairedImprovementVsRotationCm", "forwardSeconds",
    "globalAlignmentSeconds", "reconstructionSeconds",
)
PANELS = (
    ("pointMeanErrorCm", "Mean point error (cm)"),
    ("sharedPointMeanErrorCm", "Shared-region mean point error (cm)"),
    ("pairedImprovementVsRotationCm", "Improvement vs rotation-only (cm)"),
    ("depthAbsoluteRelativeError", "Depth AbsRel"),
    ("depthDeltaBelow125", "Depth accuracy: delta < 1.25"),
    ("coverage", "Valid prediction coverage"),
)


def summarize(rows):
    summaries = []
    for model in sorted({row["model"] for row in rows}):
        for baseline in sorted({row["baselineMeters"] for row in rows}):
            group = [row for row in rows if row["model"] == model and row["baselineMeters"] == baseline]
            item = {"model": model, "output": "depth_camera", "baselineMeters": baseline,
                    "availableAnchorCount": len(group), "completePredictionAnchorCount": sum(row["status"] == "ok" for row in group)}
            for metric in METRICS:
                values = [row[metric] for row in group if row.get(metric) is not None]
                item["mean_" + metric] = float(np.mean(values)) if values else None
                item["count_" + metric] = len(values)
            summaries.append(item)
    return summaries


def write_tables_and_plot(root, rows, title):
    root.mkdir(parents=True, exist_ok=True)
    references = {(row["model"], row["anchorId"]): row for row in rows if row["baselineMeters"] == 0}
    for row in rows:
        reference = references.get((row["model"], row["anchorId"]))
        row["pairedImprovementVsRotationCm"] = (
            reference["pointMeanErrorCm"] - row["pointMeanErrorCm"]
            if reference and reference["pointMeanErrorCm"] is not None and row["pointMeanErrorCm"] is not None else None
        )
    write_json(root / "metrics.json", rows)
    summary = summarize(rows)
    for filename, data in (("metrics.csv", rows), ("baseline_summary.csv", summary),
                           ("anchor_paired_changes.csv", rows)):
        if data:
            VggtAnchorMetricReport.writeTable(root / filename, data)
        else:
            (root / filename).unlink(missing_ok=True)
    if not rows:
        (root / "baseline_curves.png").unlink(missing_ok=True)
        return
    figure, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    figure.suptitle(title)
    for axis, (metric, label) in zip(axes.flat, PANELS):
        for model in sorted({row["model"] for row in summary}):
            group = [row for row in summary if row["model"] == model]
            axis.plot([row["baselineMeters"] for row in group],
                      [row["mean_" + metric] if row["mean_" + metric] is not None else np.nan for row in group],
                      marker="o", label=model)
        axis.set(xlabel="Total camera translation (m)", ylabel=label)
        axis.grid(alpha=.25)
        if metric in ("coverage", "depthDeltaBelow125"):
            axis.set_ylim(0, 1.05)
    axes[0, 0].legend()
    figure.savefig(root / "baseline_curves.png", dpi=160)
    plt.close(figure)


def read_rows(root, expected, evaluation_hash, model, inference_hash):
    rows = {}
    for path in sorted((root / "cases").glob("*/metrics.json")):
        record = read_json(path)
        case = path.parent.name
        if (case not in expected or record["identity"].get("evaluationHash") != evaluation_hash
                or record["identity"].get("configurationHash") != inference_hash
                or len(record["rows"]) != 1):
            raise ValueError(f"Unexpected/stale evaluation file: {path}")
        row = record["rows"][0]
        if row["model"] != model or row["output"] != "depth_camera" or row["caseId"] != case or row["evaluationProtocol"] != PROTOCOL:
            raise ValueError(f"Evaluation row identity mismatch: {path}")
        receipt = read_json(path.parent / "prediction_receipt.json")
        if (receipt["sha256"] != record["predictionSha256"]
                or any(receipt["identity"][key] != record["identity"][key]
                       for key in ("caseId", "configurationHash", "inputIdentity"))):
            raise ValueError(f"Evaluation/prediction receipt mismatch: {path}")
        rows[case] = record
    return rows


def write_reports(part_root, include_vggt=False):
    part_root = Path(part_root)
    manifest = read_json(part_root / "run_manifest.json")
    expected = set(manifest["caseIds"])
    evaluation_hash = read_json(part_root / "evaluation_manifest.json")["configurationHash"]
    records = read_rows(part_root, expected, evaluation_hash, "DUSt3R", manifest["configurationHash"])
    progress_path = part_root / "progress.json"
    failures = read_json(progress_path)["failures"] if progress_path.exists() else []
    failed_cases = {failure["caseId"] for failure in failures}
    rows = [record["rows"][0] for record in records.values()]
    root = part_root / "report"
    write_tables_and_plot(root, rows, f"DUSt3R — part {manifest['part']}/4, {len(records)}/{len(expected)} cases")
    bad_metric_cases = {row["caseId"] for row in rows if row["status"] != "ok"}
    completion = {"scope": "one_frozen_slice_only", "evaluationProtocol": PROTOCOL,
                  "expectedCaseCount": len(expected), "availableCaseCount": len(records),
                  "missingCases": sorted(expected - records.keys()),
                  "failedMetricRows": len(bad_metric_cases | failed_cases),
                  "evaluationFailures": failures,
                  "complete": set(records) == expected and not failures and all(row["status"] == "ok" for row in rows),
                  "output": "depth_camera", "note": "Common-crop protocol; compare with rescored VGGT, not original full-grid CSVs."}
    write_json(root / "completion.json", completion)
    if include_vggt:
        reference = part_root / "comparison"
        reference_identity = read_json(reference / "vggt_reference.json")
        if reference_identity["evaluationHash"] != evaluation_hash:
            raise ValueError("VGGT reference scoring protocol differs")
        vggt = read_rows(reference / "vggt", expected, evaluation_hash, "VGGT", reference_identity["configurationHash"])
        matched = set(records) & set(vggt)
        for case in matched:
            for key in ("targetIdentity", "inputIdentity", "evaluationHash"):
                if records[case]["identity"][key] != vggt[case]["identity"][key]:
                    raise ValueError(f"Models were not evaluated on identical inputs/targets: {case}")
        successful = {case for case in matched - failed_cases if records[case]["rows"][0]["status"] == "ok"
                      and vggt[case]["rows"][0]["status"] == "ok"}
        paired_rows = [source[case]["rows"][0] for case in sorted(successful) for source in (records, vggt)]
        write_tables_and_plot(reference / "report", paired_rows,
                              f"Matched successful cases — part {manifest['part']}/4, {len(successful)}/{len(expected)} cases")
        write_json(reference / "report/completion.json", {
            "scope": "one_frozen_slice_only", "expectedCaseCount": len(expected),
            "matchedSuccessfulCaseCount": len(successful), "unavailableOrFailedCases": sorted(expected - successful),
            "complete": successful == expected, "evaluationProtocol": PROTOCOL,
            "note": "Both curves use the same cases. Contributor counts are in baseline_summary.csv; excluded cases are listed here.",
        })
    return completion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-root", required=True, type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--allow-incomplete-part", action="store_true", help="Pilot export only")
    args = parser.parse_args()
    has_reference = (args.part_root / "comparison/vggt_reference.json").exists()
    completion = write_reports(args.part_root, include_vggt=has_reference)
    if args.export:
        from export_vggt_full_experiment import exportResultPackage
        if has_reference and not args.allow_incomplete_part:
            paired = read_json(args.part_root / "comparison/report/completion.json")
            if not paired["complete"]:
                raise SystemExit("Comparison is incomplete; finish VGGT rescoring before a full comparison export")
        print(exportResultPackage(args.part_root, args.part_root.parent, args.allow_incomplete_part))
    else:
        print(completion)
