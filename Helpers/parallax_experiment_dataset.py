"""Read the full experiment's native RGB inputs and fixed anchor evaluation targets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


class ParallaxExperimentDataset:
    def __init__(self, datasetRoot: str | Path, assignmentsPath: str | Path):
        self.root = Path(datasetRoot).resolve()
        self.assignments = json.loads(Path(assignmentsPath).read_text())
        manifestBytes = (self.root / "dataset_manifest.json").read_bytes()
        self.manifestHash = hashlib.sha256(manifestBytes).hexdigest()
        self.manifest = json.loads(manifestBytes)
        if self.manifestHash != self.assignments["datasetManifestSha256"] or self.manifest["planId"] != self.assignments["planId"]:
            raise ValueError("Dataset does not match the frozen assignment manifest")
        if not self.manifest["complete"]:
            raise ValueError("The source dataset must be complete")
        self.cases = {case["id"]: case for case in self.manifest["cases"]}
        assignedCases = [caseId for part in self.assignments["parts"].values() for caseId in part["caseIds"]]
        if len(assignedCases) != len(set(assignedCases)) or set(assignedCases) != set(self.cases):
            raise ValueError("Assignments must cover every case exactly once")
        assignedAnchors = [anchorId for part in self.assignments["parts"].values() for anchorId in part["anchorIds"]]
        if len(assignedAnchors) != len(set(assignedAnchors)) or set(assignedAnchors) != {case["anchorId"] for case in self.cases.values()}:
            raise ValueError("Assignments must cover every anchor exactly once")
        for part in self.assignments["parts"].values():
            if set(part["caseIds"]) != {caseId for caseId, case in self.cases.items() if case["anchorId"] in part["anchorIds"]}:
                raise ValueError("Every condition of an anchor must belong to its assigned part")

    @staticmethod
    def fileHash(path: str | Path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def resolvePath(self, relativePath: str, parent: Path | None = None) -> Path:
        path = ((parent or self.root) / relativePath).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Dataset path escapes its root: {relativePath}")
        return path

    def readCase(self, caseId: str) -> tuple[Path, dict]:
        case = self.cases[caseId]
        caseRoot = self.resolvePath(case["path"])
        metadata = json.loads((caseRoot / "case_manifest.json").read_text())
        if (
            metadata["id"] != caseId or metadata["anchorId"] != case["anchorId"]
            or metadata["planId"] != self.manifest["planId"]
            or metadata["baselineMeters"] != case["baselineMeters"]
            or [frame["index"] for frame in metadata["frames"]] != list(range(10))
            or (metadata["width"], metadata["height"]) != (self.manifest["width"], self.manifest["height"])
        ):
            raise ValueError(f"Case metadata/order does not match the dataset: {caseId}")
        return caseRoot, metadata

    def readImagePaths(self, caseId: str) -> list[Path]:
        caseRoot, metadata = self.readCase(caseId)
        paths = [self.resolvePath(frame["rgb"], caseRoot) for frame in metadata["frames"]]
        for path in paths:
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (metadata["width"], metadata["height"]):
                    raise ValueError(f"Expected native RGB image, without resizing: {path}")
        return paths

    def caseInputIdentity(self, caseId: str) -> str:
        caseRoot, _ = self.readCase(caseId)
        hashes = [self.fileHash(caseRoot / "case_manifest.json")]
        hashes.extend(self.fileHash(path) for path in self.readImagePaths(caseId))
        return hashlib.sha256("\n".join(hashes).encode()).hexdigest()

    def readAnchorTarget(self, anchorId: str) -> dict:
        cases = sorted((case for case in self.cases.values() if case["anchorId"] == anchorId), key=lambda case: case["baselineMeters"])
        if len(cases) != 10 or [case["baselineMeters"] for case in cases] != self.manifest["baselineLevelsMeters"]:
            raise ValueError(f"Expected all ten baseline conditions for {anchorId}")
        referencePaths = None
        commonGrid = None
        imageHashes = set()
        for case in cases:
            caseRoot, metadata = self.readCase(case["id"])
            reference = {key: self.resolvePath(metadata["reference"][key], caseRoot) for key in ("pointCloudNpz", "camera", "validMask")}
            if referencePaths is not None and reference != referencePaths:
                raise ValueError(f"Reference changes between conditions of {anchorId}")
            referencePaths = reference
            imageHashes.add(self.fileHash(self.resolvePath(metadata["frames"][0]["rgb"], caseRoot)))
            if metadata["visibility"]["pixelStride"] != 8:
                raise ValueError("Expected stride-8 starting-view visibility masks")
            with np.load(self.resolvePath(metadata["visibility"]["file"], caseRoot), allow_pickle=False) as visibility:
                grid = visibility["shared_mask"].astype(bool)
            expectedShape = ((self.manifest["height"] + 7) // 8, (self.manifest["width"] + 7) // 8)
            if grid.shape != expectedShape:
                raise ValueError(f"Visibility mask shape mismatch for {case['id']}")
            commonGrid = grid.copy() if commonGrid is None else commonGrid & grid
        if len(imageHashes) != 1:
            raise ValueError(f"Frame 00 is not identical across conditions of {anchorId}")
        with np.load(referencePaths["pointCloudNpz"], allow_pickle=False) as archive:
            points = archive["points_world"].astype(np.float64)
            pixels = archive["pixel_uv"].astype(np.int64)
        with np.load(referencePaths["camera"], allow_pickle=False) as archive:
            worldToCamera = archive["world_to_camera_cv"].astype(np.float64)
        with np.load(referencePaths["validMask"], allow_pickle=False) as archive:
            validMask = archive["valid_mask"].astype(bool)
        with np.load(referencePaths["camera"].parent / "depth" / "00.npz", allow_pickle=False) as archive:
            depth = archive["depth"].astype(np.float64)
        height, width = self.manifest["height"], self.manifest["width"]
        if (
            validMask.shape != (height, width) or depth.shape != (height, width)
            or pixels.shape != (len(points), 2) or points.shape != (len(pixels), 3)
            or not np.isfinite(points).all() or (pixels < 0).any()
            or (pixels[:, 0] >= width).any() or (pixels[:, 1] >= height).any()
        ):
            raise ValueError(f"Invalid reference points/pixels for {anchorId}")
        columns, rows = pixels.T
        if len(np.unique(rows * width + columns)) != len(points) or len(points) != int(validMask.sum()) or not validMask[rows, columns].all():
            raise ValueError(f"Reference point provenance does not match the fixed validity mask for {anchorId}")
        if not (np.isfinite(depth[rows, columns]) & (depth[rows, columns] > 0)).all():
            raise ValueError(f"Invalid GT depth at reference points for {anchorId}")
        sharedPoints = (columns % 8 == 0) & (rows % 8 == 0)
        sharedPoints &= commonGrid[rows // 8, columns // 8]
        return {
            "anchorId": anchorId, "points": points @ worldToCamera[:3, :3].T + worldToCamera[:3, 3],
            "pixels": pixels, "depth": depth[rows, columns], "sharedPoints": sharedPoints,
            "width": width, "height": height,
            "identity": hashlib.sha256(points.tobytes() + pixels.tobytes() + worldToCamera.tobytes() + depth.tobytes() + sharedPoints.tobytes()).hexdigest(),
        }
