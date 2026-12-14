"""Read the explicit RGB-D dataset contract written by the converter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class RgbdFrameDataset:
    """Keep small frame metadata in memory; load depth only when requested."""

    def __init__(self, datasetDirectory):
        self.datasetDirectory = Path(datasetDirectory).resolve()
        manifestPath = self.datasetDirectory / "dataset.json"
        self.manifest = json.loads(manifestPath.read_text())
        if self.manifest["schemaVersion"] != 1:
            raise ValueError("Unsupported RGB-D dataset schema.")
        self.frames = [json.loads(line) for line in self.resolveDatasetPath(
            self.manifest["framesFilePath"]).read_text().splitlines() if line.strip()]
        frameNumbers = [frame["frameNumber"] for frame in self.frames]
        if frameNumbers != sorted(set(frameNumbers)):
            raise ValueError("Frame numbers must be unique and increasing.")
        if len(self.frames) != self.manifest["frameCount"]:
            raise ValueError("Manifest frame count does not match frames.jsonl.")

    def resolveDatasetPath(self, relativePath):
        """Resolve contract media paths and reject accidental path escapes."""
        resolvedPath = (self.datasetDirectory / relativePath).resolve()
        if not resolvedPath.is_relative_to(self.datasetDirectory):
            raise ValueError(f"Media path escapes dataset folder: {relativePath}")
        return resolvedPath

    def loadFrameGeometry(self, frameRecord, overlapScorer):
        """Load one depth map and prepare it using the caller's explicit scorer."""
        if not frameRecord["eligibleForOverlap"]:
            raise ValueError(f"Frame {frameRecord['frameNumber']} lacks usable depth/pose.")
        depthMeters = np.load(self.resolveDatasetPath(frameRecord["depthFilePath"]), allow_pickle=False)
        if list(depthMeters.shape) != [frameRecord["height"], frameRecord["width"]]:
            raise ValueError("Depth dimensions disagree with the per-frame calibration.")
        return overlapScorer.prepareFrameGeometry(depthMeters, frameRecord["intrinsicsMatrix"],
                                                  frameRecord["cameraToWorldMatrix"])
