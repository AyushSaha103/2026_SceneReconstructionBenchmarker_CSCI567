"""Combine per-case scores into paired, equally weighted anchor summaries and plots."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class VggtAnchorMetricReport:
    @staticmethod
    def writeTable(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        fields = list(dict.fromkeys(key for row in rows for key in row if key != "alignmentTransform"))
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def writeReport(rows: list[dict], outputRoot: Path, expectedCaseCount: int, missingCases: list[str]) -> dict:
        outputRoot.mkdir(parents=True, exist_ok=True)
        rows = sorted(rows, key=lambda row: (row["anchorId"], row["baselineMeters"], row["output"]))
        rotationRows = {(row["anchorId"], row["output"]): row for row in rows if row["baselineMeters"] == 0}
        for row in rows:
            reference = rotationRows.get((row["anchorId"], row["output"]))
            row["pairedImprovementVsRotationCm"] = (
                reference["pointMeanErrorCm"] - row["pointMeanErrorCm"]
                if reference and reference["pointMeanErrorCm"] is not None and row["pointMeanErrorCm"] is not None else None
            )
        (outputRoot / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        VggtAnchorMetricReport.writeTable(outputRoot / "metrics.csv", rows)
        summaries = []
        fields = ("pointMeanErrorCm", "pointMedianErrorCm", "pointP90ErrorCm", "coverage", "sharedPointMeanErrorCm", "depthAbsoluteRelativeError", "depthDeltaBelow125", "pairedImprovementVsRotationCm")
        for output in sorted({row["output"] for row in rows}):
            for baseline in sorted({row["baselineMeters"] for row in rows}):
                group = [row for row in rows if row["output"] == output and row["baselineMeters"] == baseline]
                summary = {"output": output, "baselineMeters": baseline, "availableAnchorCount": len(group), "completePredictionAnchorCount": sum(row["status"] == "ok" for row in group)}
                for field in fields:
                    values = [row[field] for row in group if row.get(field) is not None]
                    summary["mean_" + field] = float(np.mean(values)) if values else None
                    summary["count_" + field] = len(values)
                summaries.append(summary)
        VggtAnchorMetricReport.writeTable(outputRoot / "baseline_summary.csv", summaries)
        VggtAnchorMetricReport.writeTable(outputRoot / "anchor_paired_changes.csv", [
            {key: row[key] for key in ("caseId", "anchorId", "scene", "collection", "baselineMeters", "output", "pointMeanErrorCm", "pairedImprovementVsRotationCm")}
            for row in rows
        ])
        if summaries:
            figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
            for output in sorted({row["output"] for row in summaries}):
                group = [row for row in summaries if row["output"] == output]
                baselines = [row["baselineMeters"] for row in group]
                for axis, field, label in zip(axes, ("mean_pointMeanErrorCm", "mean_pairedImprovementVsRotationCm", "mean_coverage"), ("Mean anchor point error (cm)", "Improvement vs rotation-only (cm)", "Valid prediction coverage")):
                    axis.plot(baselines, [np.nan if row[field] is None else row[field] for row in group], marker="o", label=output)
                    axis.set(xlabel="Total camera translation (m)", ylabel=label)
                    axis.grid(alpha=.25)
            axes[0].legend()
            axes[1].axhline(0, color="gray", linewidth=.8)
            axes[2].set_ylim(0, 1.05)
            figure.savefig(outputRoot / "baseline_curves.png", dpi=150)
            plt.close(figure)
        report = {
            "expectedCaseCount": expectedCaseCount, "availableCaseCount": len({row["caseId"] for row in rows}),
            "missingCases": missingCases, "failedMetricRows": sum(row["status"] != "ok" for row in rows),
            "complete": not missingCases and len(rows) == 2 * expectedCaseCount and all(row["status"] == "ok" for row in rows),
            "aggregation": "Equal weight per available anchor at each baseline; paired changes use the same anchor's rotation-only condition. No pixel pooling or independent-frame confidence intervals.",
        }
        (outputRoot / "completion.json").write_text(json.dumps(report, indent=2) + "\n")
        (outputRoot / "results_summary.txt").write_text(
            f"Complete: {report['complete']}\nCases: {report['availableCaseCount']}/{expectedCaseCount}\n"
            f"Failed metric rows: {report['failedMetricRows']}\nMissing cases: {len(missingCases)}\n"
            "Primary: depth_camera; secondary: point_head. Point errors are centimeters after one anchor-only similarity fit per output.\n"
            "Positive paired improvement means lower error than rotation-only. Averages of medians/p90 are means of per-anchor statistics, not pooled quantiles.\n"
            "Inspect coverage and per-metric contributor counts; partial results must not be presented as complete.\n"
        )
        return report
