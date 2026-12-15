"""Run or resume inference and anchor-only evaluation for exactly one assigned part."""

import argparse
import json
from pathlib import Path

from Helpers.parallax_experiment_dataset import ParallaxExperimentDataset

ASSIGNMENTS_PATH = Path(__file__).resolve().parent / "Inputs" / "FullExperiment" / "assignments.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path, help="Persistent run directory shared by the four parts")
    parser.add_argument("--local-work-root", type=Path, default=Path("Outputs/full_experiment_work"))
    parser.add_argument("--checkpoint", type=Path, default=Path("Models/vggt_1b.pt"))
    parser.add_argument("--part", required=True, type=int, choices=range(1, 5))
    parser.add_argument("--owner", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max-anchors", type=int, help="Pilot only: process this many of the assigned anchors; resume without this option")
    parser.add_argument("--preflight", action="store_true", help="Validate assigned inputs/GT and show ownership without loading VGGT")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true", help="Evaluate saved predictions on CPU; no checkpoint or GPU required")
    mode.add_argument("--inference-only", action="store_true", help="Persist predictions and receipts, deferring evaluation to a CPU runtime")
    args = parser.parse_args()
    dataset = ParallaxExperimentDataset(args.dataset_root, ASSIGNMENTS_PATH)
    part = dataset.assignments["parts"][str(args.part)]
    if args.preflight:
        for anchorId in part["anchorIds"]:
            dataset.readAnchorTarget(anchorId)
        for caseId in part["caseIds"]:
            dataset.readImagePaths(caseId)
        print(json.dumps({"part": args.part, "owner": args.owner, "anchorIds": part["anchorIds"], "caseIds": part["caseIds"], "caseCount": len(part["caseIds"]), "status": "preflight_passed"}, indent=2))
    else:
        from Helpers.vggt_full_experiment_runner import VggtFullExperimentRunner
        result = VggtFullExperimentRunner.runPart(
            args.dataset_root, ASSIGNMENTS_PATH, args.output_root, args.local_work_root,
            args.checkpoint, args.part, args.owner, args.device, args.precision,
            args.max_anchors, args.evaluate_only,
            inferenceOnly=args.inference_only,
        )
        print(json.dumps(result, indent=2))
        if result["failures"]:
            raise SystemExit("Some cases failed. Fix the cause and rerun the same part; verified predictions will be reused.")
