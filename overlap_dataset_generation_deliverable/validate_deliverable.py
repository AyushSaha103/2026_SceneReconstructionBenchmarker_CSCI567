"""Validate packaged frame tables, relative paths, point associations and examples.

This uses no COLMAP imports. It can run after formatting or after sampling and
checks real artifact contents, rather than requiring an external workspace.
"""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

from Helpers.point_cloud_visibility import PointCloudVisibility
from Helpers.rgbd_frame_dataset import RgbdFrameDataset
from Helpers.selected_frame_point_cloud_extractor import SelectedFramePointCloudExtractor


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = REPO_ROOT / "overlap_dataset_generation_deliverable"
VERIFY_ARCHIVE_HASHES = False  # True rereads all packaged source archives.
POINT_CHUNK_SIZE = 250_000
VISIBILITY_SAMPLES_PER_FRAME = 128
REPORT_PATH = BASE_DIR / "Docs/validation_results.json"


def resolvePackageFile(ownerDirectory, relativePath):
    path = (ownerDirectory / relativePath).resolve()
    if not path.is_relative_to(BASE_DIR) or not path.is_file():
        raise ValueError(f"Artifact path is missing or outside this package: {path}")
    return path


def validateVisibilityOutput(directory, manifest, sourceResources):
    """Verify all union coordinates/IDs and sampled per-frame depth visibility."""
    sourcePath = resolvePackageFile(directory, manifest["sourceCloudFilePath"])
    if sourcePath not in sourceResources:
        sourceResources[sourcePath] = (PlyData.read(sourcePath, mmap="r")["vertex"].data,
                                       SelectedFramePointCloudExtractor.hashFile(sourcePath))
    vertices, sourceHash = sourceResources[sourcePath]
    if sourceHash != manifest["sourceCloudSha256"]:
        raise ValueError("Reference source hash changed.")
    datasetDirectory = (directory / manifest["sourceDatasetDirectory"]).resolve()
    if not datasetDirectory.is_relative_to(BASE_DIR):
        raise ValueError("Dataset reference escapes the package.")
    dataset = RgbdFrameDataset(datasetDirectory)
    for path, expected in ((datasetDirectory / "dataset.json", manifest["sourceDatasetManifestSha256"]),
                           (datasetDirectory / "frames.jsonl", manifest["sourceFrameIndexSha256"])):
        if SelectedFramePointCloudExtractor.hashFile(path) != expected:
            raise ValueError("Visibility dataset/index hash mismatch.")
    if manifest["selectionManifest"]:
        selectionPath = resolvePackageFile(directory, manifest["selectionManifest"]["filePath"])
        if SelectedFramePointCloudExtractor.hashFile(selectionPath) != manifest["selectionManifest"]["sha256"]:
            raise ValueError("Selection provenance hash mismatch.")
    combined = manifest["combinedView"]
    ids = np.load(resolvePackageFile(directory, combined["sourcePointIdsFilePath"]), allow_pickle=False, mmap_mode="r")
    counts = np.load(resolvePackageFile(directory, combined["visibleFrameCountsFilePath"]), allow_pickle=False, mmap_mode="r")
    outputPoints = PlyData.read(resolvePackageFile(directory, combined["pointCloudFilePath"]), mmap="r")["vertex"].data
    if not (len(ids) == len(counts) == len(outputPoints) == combined["pointCount"]):
        raise ValueError("Combined point/ID/count lengths disagree.")
    previous = -1
    supportSum = 0
    for start in range(0, len(ids), POINT_CHUNK_SIZE):
        blockIds = ids[start:start+POINT_CHUNK_SIZE]
        blockCounts = counts[start:start+POINT_CHUNK_SIZE]
        if (int(blockIds[0]) <= previous or np.any(blockIds[1:] <= blockIds[:-1])
                or int(blockIds[-1]) >= len(vertices) or np.any(blockCounts < manifest["parameters"]["minVisibleFrameCount"])
                or np.any(blockCounts > len(manifest["frames"]))):
            raise ValueError("Invalid combined source IDs or visibility counts.")
        reference = vertices[blockIds]
        for field in outputPoints.dtype.names:
            np.testing.assert_array_equal(outputPoints[field][start:start+len(blockIds)], reference[field])
        supportSum += int(blockCounts.sum(dtype=np.uint64))
        previous = int(blockIds[-1])
    frameLookup = {frame["frameNumber"]: frame for frame in dataset.frames}
    visibilityTest = PointCloudVisibility(manifest["parameters"]["absoluteToleranceMeters"],
                                         manifest["parameters"]["relativeTolerance"])
    framePointSum = 0
    for view in manifest["frames"]:
        frameIds = np.load(resolvePackageFile(directory, view["pointIdsFilePath"]), allow_pickle=False, mmap_mode="r")
        if len(frameIds) != view["visiblePointCount"]:
            raise ValueError("Per-frame source ID count mismatch.")
        if sum(view["classificationCounts"].values()) != len(vertices):
            raise ValueError("Per-frame classifications do not partition the source cloud.")
        if view["pointCloudFilePath"]:
            if PlyData.read(resolvePackageFile(directory, view["pointCloudFilePath"]), mmap="r")["vertex"].count != len(frameIds):
                raise ValueError("Materialized per-frame PLY count mismatch.")
        previous = -1
        for start in range(0, len(frameIds), POINT_CHUNK_SIZE):
            block = frameIds[start:start+POINT_CHUNK_SIZE]
            if int(block[0]) <= previous or np.any(block[1:] <= block[:-1]) or int(block[-1]) >= len(vertices):
                raise ValueError("Per-frame point IDs are not unique ordered source indices.")
            previous = int(block[-1])
        frame = frameLookup[view["frameNumber"]]
        depthPath = dataset.resolveDatasetPath(frame["depthFilePath"])
        imagePath = dataset.resolveDatasetPath(frame["rgbFilePath"])
        if (SelectedFramePointCloudExtractor.hashFile(depthPath) != view["sourceDepthSha256"]
                or SelectedFramePointCloudExtractor.hashFile(imagePath) != view["sourceRgbSha256"]):
            raise ValueError("Selected source media hash mismatch.")
        if len(frameIds):
            sampleIds = frameIds[np.unique(np.linspace(0, len(frameIds)-1, min(len(frameIds), VISIBILITY_SAMPLES_PER_FRAME)).astype(int))]
            sample = vertices[sampleIds]
            points = np.column_stack([sample[axis] for axis in ("x", "y", "z")])
            result = visibilityTest.determineViewablePoints(points, frame, np.load(depthPath, allow_pickle=False))
            if not result["visibleMask"].all():
                raise ValueError("Exported per-frame source IDs lack reference-depth visibility support.")
        framePointSum += len(frameIds)
    if manifest["parameters"]["minVisibleFrameCount"] == 1 and supportSum != framePointSum:
        raise ValueError("Combined support sum disagrees with per-frame associations.")
    return {"directory": str(directory.relative_to(REPO_ROOT)), "frameCount": len(manifest["frames"]),
            "sourcePointCount": len(vertices), "combinedPointCount": len(ids),
            "perFrameVisiblePointCountSum": framePointSum}


def validateDeliverable():
    cv2.setNumThreads(1)
    dataRoot = BASE_DIR / "Datasets/Normalized/ETH3D"
    catalog = json.loads((dataRoot / "catalog.json").read_text())
    expectedCounts = {"delivery_area": 237, "electro": 300, "forest": 257, "playground": 240, "terrains": 165}
    dataResults = []
    for scene in catalog["scenes"]:
        if [stream["cameraId"] for stream in scene["streams"]] != [4]:
            raise ValueError("Packaged data must contain only camera 4 for each scene.")
        directory = dataRoot / scene["sceneDirectory"] / "camera_4"
        dataset = RgbdFrameDataset(directory)
        if len(dataset.frames) != expectedCounts[scene["sceneName"]]:
            raise ValueError("Unexpected packaged source frame count.")
        with (directory / "frames.csv").open(newline="") as tableFile:
            table = list(csv.DictReader(tableFile))
        if len(table) != len(dataset.frames):
            raise ValueError("Normalized CSV/JSONL row counts differ.")
        for frame, row in zip(dataset.frames, table):
            if int(row["frameNumber"]) != frame["frameNumber"]:
                raise ValueError("Normalized CSV frame identity mismatch.")
            image = cv2.imread(str(dataset.resolveDatasetPath(frame["rgbFilePath"])), cv2.IMREAD_UNCHANGED)
            depth = np.load(dataset.resolveDatasetPath(frame["depthFilePath"]), allow_pickle=False)
            if (image is None or image.shape != (frame["height"], frame["width"], 3)
                    or depth.shape != image.shape[:2] or depth.dtype != np.float32
                    or not np.isfinite(depth).all() or np.any(depth < 0)):
                raise ValueError("Normalized RGB/depth data are inconsistent.")
            np.testing.assert_allclose(np.array(frame["worldToCameraMatrix"]) @ frame["cameraToWorldMatrix"], np.eye(4), atol=1e-10)
        sourceRoot = (directory / dataset.manifest["sourceDirectory"]).resolve()
        for cloudKey in ("pointCloud", "evaluationPointCloud"):
            for scan in dataset.manifest[cloudKey]["sourceScans"]:
                resolvePackageFile(sourceRoot, scan["filePath"])
        dataResults.append({"scene": scene["sceneName"], "camera": 4, "frameCount": len(dataset.frames)})
        print(f"Validated all normalized frames: {scene['sceneName']}", flush=True)
    if set(result["scene"] for result in dataResults) != set(expectedCounts):
        raise ValueError("Packaged scene list is incomplete.")
    for path in (BASE_DIR / "Datasets").rglob('*'):
        if path.is_symlink():
            raise ValueError("Dataset package contains a symbolic link.")
    rawRoot = BASE_DIR / "Datasets/Raw/ETH3D"
    archives = json.loads((rawRoot / "download_manifest.json").read_text())["archives"]
    if len(archives) != 30:
        raise ValueError("Expected all 30 ETH3D source archives.")
    for archive in archives.values():
        archivePath = resolvePackageFile(rawRoot, archive["archiveFilePath"])
        if archivePath.stat().st_size != archive["bytes"]:
            raise ValueError("Packaged archive size differs from provenance.")
        if VERIFY_ARCHIVE_HASHES and SelectedFramePointCloudExtractor.hashFile(archivePath) != archive["sha256"]:
            raise ValueError("Packaged archive hash differs from provenance.")
    sourceResources, examples = {}, []
    for manifestPath in sorted((BASE_DIR / "Outputs").glob("*/sampled_frames.json")):
        manifest = json.loads(manifestPath.read_text())
        directory = manifestPath.parent
        for frame in manifest["selectedFrames"]:
            if (manifest["requireTargetTolerance"] and frame["incomingOverlap"] is not None
                    and abs(frame["incomingOverlap"]-manifest["targetOverlap"]) > manifest["overlapTolerance"]):
                raise ValueError("Strict sample contains a target-overlap miss.")
            for key in ("rgbFilePath", "depthFilePath", "sourceCloudFilePath", "visiblePointIdsFilePath"):
                resolvePackageFile(directory, frame[key])
        visibilityPath = resolvePackageFile(directory, manifest["visibilityManifestFilePath"])
        result = validateVisibilityOutput(visibilityPath.parent, json.loads(visibilityPath.read_text()), sourceResources)
        result.update({"datasetName": manifest["datasetName"], "targetOverlap": manifest["targetOverlap"],
                       "samplingStatus": manifest["samplingStatus"]})
        examples.append(result)
        print(f"Validated selected frame/cloud associations: {directory.name}", flush=True)
    singleFrames = []
    for visibilityPath in sorted((BASE_DIR / "Outputs").glob("*/visibility_manifest.json")):
        singleFrames.append(validateVisibilityOutput(visibilityPath.parent, json.loads(visibilityPath.read_text()), sourceResources))
    report = {"validatedAtUtc": datetime.now(timezone.utc).isoformat(), "datasets": dataResults,
              "archiveCount": len(archives), "archiveHashesRecomputed": VERIFY_ARCHIVE_HASHES,
              "sampledExamples": examples, "singleImageExamples": singleFrames,
              "allCheckedRuntimePathsArePackageLocal": True}
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Validation report: {REPORT_PATH.relative_to(REPO_ROOT)}", flush=True)
    return report


if __name__ == "__main__":
    validateDeliverable()
