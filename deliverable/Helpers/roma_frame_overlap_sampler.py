"""Chronological RGB-D frame selection using measured ground-truth overlap."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


class RomaFrameOverlapSampler:
    """Select frames near a target without assuming overlap is monotonic globally.

    Each anchor scans future eligible frames chronologically. The first value
    inside tolerance is selected. Otherwise, at the first measured crossing
    below target, choose the closer of that frame and the preceding above-target
    frame. If the earlier frame wins, replay all later candidates from the new
    anchor. Missing measurements never count as zero overlap.
    """

    def __init__(self, overlapScorer):
        self.overlapScorer = overlapScorer

    def sampleDatasetFrames(self, dataset, outputDirectory, targetOverlap=0.8,
                            overlapTolerance=0.03, maxSourceFrameCount=None,
                            requireTargetTolerance=False):
        """Export selected full-resolution RGB PNGs and a complete pair audit.

        This is a sequential sampler, not a global optimization over all frame
        subsets. A jump across target may be unavoidable; achieved overlap and
        tolerance status are always recorded. No final endpoint is forced in.
        """
        if not 0 <= targetOverlap <= 1 or not 0 <= overlapTolerance <= 1:
            raise ValueError("Overlap target and tolerance must be in [0, 1].")
        if maxSourceFrameCount is not None and (not isinstance(maxSourceFrameCount, int) or maxSourceFrameCount < 1):
            raise ValueError("maxSourceFrameCount must be None or a positive integer.")
        outputDirectory = Path(outputDirectory).resolve()
        if outputDirectory.exists():
            raise FileExistsError(f"Choose a new output folder: {outputDirectory}")
        sourceFrames = dataset.frames[:maxSourceFrameCount]
        eligibleFrames, skippedFrames = [], []
        for frame in sourceFrames:
            if frame["eligibleForOverlap"]:
                eligibleFrames.append(frame)
            else:
                skippedFrames.append({"frameNumber": frame["frameNumber"], "reasons": frame["ineligibleReasons"]})
        if not eligibleFrames:
            raise ValueError("No eligible frames in the requested source range.")
        outputDirectory.parent.mkdir(parents=True, exist_ok=True)
        stagingDirectory = Path(tempfile.mkdtemp(prefix=f".{outputDirectory.name}_", dir=outputDirectory.parent))
        try:
            (stagingDirectory / "rgb").mkdir()
            # Select the first frame with sufficient sampled source depth. A
            # sparse first anchor must not prevent all later measurements.
            anchorIndex = 0
            while anchorIndex < len(eligibleFrames):
                anchorGeometry = dataset.loadFrameGeometry(eligibleFrames[anchorIndex], self.overlapScorer)
                sourceDepth = anchorGeometry["depth"]
                if float((sourceDepth > 0).sum()) / sourceDepth.numel() >= self.overlapScorer.parameters["minValidDepthFraction"]:
                    break
                skippedFrames.append({"frameNumber": eligibleFrames[anchorIndex]["frameNumber"], "reasons": ["insufficient_valid_source_depth_for_anchor"]})
                anchorIndex += 1
            if anchorIndex == len(eligibleFrames):
                raise ValueError("No frame has enough depth to serve as an anchor.")
            selectedFrames = [{"frameRecord": eligibleFrames[anchorIndex], "selectionReason": "first_usable_frame",
                               "incomingPairMeasurement": None, "withinTargetTolerance": None}]
            candidateIndex, previousAboveTarget, comparisonCount = anchorIndex + 1, None, 0
            with (stagingDirectory / "pair_scores.jsonl").open("w") as auditFile:
                while candidateIndex < len(eligibleFrames):
                    candidateGeometry = dataset.loadFrameGeometry(eligibleFrames[candidateIndex], self.overlapScorer)
                    measurement = self.overlapScorer.scoreFramePair(anchorGeometry, candidateGeometry)
                    comparisonCount += 1
                    pairRecord = {"comparisonNumber": comparisonCount,
                                  "anchorFrameNumber": eligibleFrames[anchorIndex]["frameNumber"],
                                  "candidateFrameNumber": eligibleFrames[candidateIndex]["frameNumber"], **measurement}
                    auditFile.write(json.dumps(pairRecord, allow_nan=False) + "\n")
                    score = measurement["overlap"]
                    selectedCandidate, selectionReason = None, None
                    if score is None:
                        candidateIndex += 1
                        continue
                    # The public combined pipeline requests strict sampling.
                    # Scan future candidates for the first measured tolerance
                    # hit, including revisits; never relabel a missed target as
                    # a successful sample. Legacy closest-crossing behavior is
                    # retained behind the explicit approximate-mode option.
                    if requireTargetTolerance and abs(score-targetOverlap) > overlapTolerance:
                        candidateIndex += 1
                        continue
                    if abs(score - targetOverlap) <= overlapTolerance:
                        selectedCandidate = (candidateIndex, pairRecord, candidateGeometry)
                        selectionReason = "within_target_tolerance"
                    elif score < targetOverlap:
                        selectedCandidate = (candidateIndex, pairRecord, candidateGeometry)
                        selectionReason = "first_target_crossing"
                        if (previousAboveTarget is not None
                                and abs(previousAboveTarget[1]["overlap"] - targetOverlap) < abs(score - targetOverlap)):
                            selectedCandidate = previousAboveTarget
                            selectionReason = "closer_frame_before_crossing"
                    else:
                        previousAboveTarget = (candidateIndex, pairRecord, candidateGeometry)
                    if selectedCandidate is None:
                        candidateIndex += 1
                        continue
                    anchorIndex, chosenPair, anchorGeometry = selectedCandidate
                    selectedFrames.append({"frameRecord": eligibleFrames[anchorIndex], "selectionReason": selectionReason,
                                           "incomingPairMeasurement": chosenPair,
                                           "withinTargetTolerance": abs(chosenPair["overlap"] - targetOverlap) <= overlapTolerance})
                    candidateIndex = anchorIndex + 1
                    previousAboveTarget = None
                    if len(selectedFrames) % 25 == 0:
                        print(f"Selected {len(selectedFrames)} frames; current source frame {eligibleFrames[anchorIndex]['frameNumber']}", flush=True)
            for selected in selectedFrames:
                frameRecord = selected["frameRecord"]
                outputRgbPath = f"rgb/{frameRecord['frameNumber']:06d}.png"
                shutil.copy2(dataset.resolveDatasetPath(frameRecord["rgbFilePath"]), stagingDirectory / outputRgbPath)
                selected["rgbFilePath"] = outputRgbPath
            manifestFile = dataset.datasetDirectory / "dataset.json"
            framesFile = dataset.resolveDatasetPath(dataset.manifest["framesFilePath"])
            vendorProvenance = json.loads((Path(__file__).resolve().parents[1] / "Vendor/RoMa/provenance.json").read_text())
            result = {"schemaVersion": 1, "overlapMethod": "ground_truth_geometry_using_roma_utilities",
                      "learnedModelUsed": False, "symmetricReduction": "minimum",
                      "targetOverlap": targetOverlap, "overlapTolerance": overlapTolerance,
                      "requireTargetTolerance": requireTargetTolerance,
                      "scorerParameters": self.overlapScorer.parameters, "romaProvenance": vendorProvenance,
                      "sourceDatasetDirectory": os.path.relpath(dataset.datasetDirectory, outputDirectory),
                      "sourceDatasetManifestSha256": hashlib.sha256(manifestFile.read_bytes()).hexdigest(),
                      "sourceFrameIndexSha256": hashlib.sha256(framesFile.read_bytes()).hexdigest(),
                      "maxSourceFrameCount": maxSourceFrameCount, "consideredSourceFrameCount": len(sourceFrames),
                      "comparisonCount": comparisonCount, "selectedFrameCount": len(selectedFrames),
                      "skippedIneligibleFrames": skippedFrames,
                      "trailingEligibleFramesNotSelected": len(eligibleFrames) - anchorIndex - 1,
                      "selectionPolicy": ("first reliable tolerance hit in chronological order; no forced endpoint"
                                          if requireTargetTolerance else "first tolerance hit, else nearest frame bracketing first measured crossing; replay after earlier choice; no forced endpoint"),
                      "selectedFrames": selectedFrames}
            (stagingDirectory / "selected_frames.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            if outputDirectory.exists():
                raise FileExistsError(outputDirectory)
            stagingDirectory.rename(outputDirectory)
        except BaseException:
            shutil.rmtree(stagingDirectory)
            raise
        print(f"Selected {len(selectedFrames)} images: {outputDirectory / 'rgb'}", flush=True)
        return result
