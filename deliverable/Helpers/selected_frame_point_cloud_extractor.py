"""Associate selected calibrated images with visible independent laser points.

All output clouds retain scene-world coordinates. Source PLY row indices are
the point identity; the exact source hash disambiguates different references.
The full cloud is memory-mapped and processed in bounded blocks. Per-frame
views normally store indices instead of repeating millions of XYZ records.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from plyfile import PlyData

from Helpers.binary_point_cloud_writer import BinaryPointCloudWriter
from Helpers.point_cloud_visibility import PointCloudVisibility
from Helpers.rgbd_frame_dataset import RgbdFrameDataset


class SelectedFramePointCloudExtractor:
    def __init__(self, visibilityTest, pointChunkSize=250_000, maxDepthMemoryBytes=1024**3,
                 previewPointCount=12_000):
        if any(not isinstance(value, int) or value < 1 for value in (pointChunkSize, maxDepthMemoryBytes, previewPointCount)):
            raise ValueError("Chunk, depth-memory and preview limits must be positive integers.")
        self.visibilityTest = visibilityTest
        self.parameters = {"pointChunkSize": pointChunkSize, "maxDepthMemoryBytes": maxDepthMemoryBytes,
                           "previewPointCount": previewPointCount, **visibilityTest.parameters}

    @staticmethod
    def hashFile(filePath):
        digest = hashlib.sha256()
        with Path(filePath).open("rb") as inputFile:
            for chunk in iter(lambda: inputFile.read(8*1024*1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def extractFrameView(self, datasetDirectory, frameNumber, outputDirectory,
                         sourceCloudKey="evaluationPointCloud", exportPointCloud=True):
        """Public single-image API: export its supported cloud and original IDs."""
        dataset = RgbdFrameDataset(datasetDirectory)
        return self.extractDatasetViews(dataset, [frameNumber], outputDirectory, sourceCloudKey,
                                        exportPerFramePointClouds=exportPointCloud)

    def extractSelectedFrameViews(self, selectionManifestPath, outputDirectory,
                                  sourceCloudKey="evaluationPointCloud", minVisibleFrameCount=1,
                                  exportPerFramePointClouds=False):
        """Verify the sampler's inputs and extract per-frame and combined views."""
        selectionManifestPath = Path(selectionManifestPath).resolve()
        selection = json.loads(selectionManifestPath.read_text())
        dataset = RgbdFrameDataset(selectionManifestPath.parent / selection["sourceDatasetDirectory"])
        for filePath, expectedHash in (
                (dataset.datasetDirectory / "dataset.json", selection["sourceDatasetManifestSha256"]),
                (dataset.resolveDatasetPath(dataset.manifest["framesFilePath"]), selection["sourceFrameIndexSha256"])):
            if self.hashFile(filePath) != expectedHash:
                raise ValueError("Selected-set source hash does not match the canonical dataset.")
        canonicalFrames = {frame["frameNumber"]: frame for frame in dataset.frames}
        frameNumbers = []
        for selected in selection["selectedFrames"]:
            frame = selected["frameRecord"]
            if canonicalFrames.get(frame["frameNumber"]) != frame:
                raise ValueError("Selected frame metadata differs from the canonical dataset.")
            frameNumbers.append(frame["frameNumber"])
        provenance = {"filePath": os.path.relpath(selectionManifestPath, Path(outputDirectory).resolve()),
                      "sha256": self.hashFile(selectionManifestPath)}
        return self.extractDatasetViews(dataset, frameNumbers, outputDirectory, sourceCloudKey,
                                        minVisibleFrameCount, exportPerFramePointClouds, provenance)

    def extractDatasetViews(self, dataset, frameNumbers, outputDirectory,
                            sourceCloudKey="evaluationPointCloud", minVisibleFrameCount=1,
                            exportPerFramePointClouds=False, selectionProvenance=None):
        """Project the chosen source cloud into explicit reference-depth frames.

        Missing depth is unknown evidence, never a visible point. A default
        union needs support in at least one frame. minVisibleFrameCount > 1 is
        an explicitly different reference policy. Depth images are loaded once
        within a checked memory limit; no N_points x N_frames matrix is built.
        """
        outputDirectory = Path(outputDirectory).resolve()
        if outputDirectory.exists():
            raise FileExistsError(f"Choose a new visibility output folder: {outputDirectory}")
        if not frameNumbers or frameNumbers != sorted(set(frameNumbers)):
            raise ValueError("Frame numbers must be nonempty, unique and increasing.")
        if not isinstance(minVisibleFrameCount, int) or not 1 <= minVisibleFrameCount <= len(frameNumbers):
            raise ValueError("minVisibleFrameCount must be between one and the selected frame count.")
        if dataset.manifest.get("depthUnits") != "meters" or dataset.manifest.get("depthMeaning") != "optical_axis_z":
            raise ValueError("Visibility requires optical-axis depth in meters.")
        if dataset.manifest.get("pixelCenters") != "integer":
            raise ValueError("Visibility requires normalized integer-center calibration.")
        cloud = dataset.manifest.get(sourceCloudKey)
        if not cloud or not cloud.get("independentGroundTruth"):
            raise ValueError("Choose an explicitly independent reference cloud from the dataset manifest.")
        if cloud.get("coordinateFrame") != dataset.manifest.get("worldCoordinateFrame"):
            raise ValueError("Cloud and camera coordinate frames differ.")
        sourceCloudPath = dataset.resolveDatasetPath(cloud["filePath"])
        sourceStat = sourceCloudPath.stat()
        sourceHash = self.hashFile(sourceCloudPath)
        vertices = PlyData.read(sourceCloudPath, mmap="r")["vertex"].data
        if len(vertices) != cloud["pointCount"]:
            raise ValueError("Source cloud point count disagrees with its manifest.")
        frameLookup = {frame["frameNumber"]: frame for frame in dataset.frames}
        frames, geometries, mediaHashes, depthBytes = [], [], [], 0
        for frameNumber in frameNumbers:
            if frameNumber not in frameLookup or not frameLookup[frameNumber]["eligibleForOverlap"]:
                raise ValueError(f"Frame {frameNumber} lacks canonical depth/pose data.")
            frame = frameLookup[frameNumber]
            depthBytes += frame["width"]*frame["height"]*4
            if depthBytes > self.parameters["maxDepthMemoryBytes"]:
                raise ValueError("Selected depth images exceed maxDepthMemoryBytes; increase the explicit memory limit.")
            depth = np.load(dataset.resolveDatasetPath(frame["depthFilePath"]), allow_pickle=False)
            if depth.dtype != np.float32:
                raise ValueError("Expected normalized float32 depth maps.")
            geometries.append(self.visibilityTest.prepareFrame(frame, depth))
            mediaHashes.append({"sourceDepthSha256": self.hashFile(dataset.resolveDatasetPath(frame["depthFilePath"])),
                                "sourceRgbSha256": self.hashFile(dataset.resolveDatasetPath(frame["rgbFilePath"]))})
            frames.append(frame)
        outputDirectory.parent.mkdir(parents=True, exist_ok=True)
        stagingDirectory = Path(tempfile.mkdtemp(prefix=f".{outputDirectory.name}_", dir=outputDirectory.parent))
        writer = None
        try:
            (stagingDirectory / "per_frame").mkdir()
            (stagingDirectory / "overlays").mkdir()
            rawPaths = [stagingDirectory / "per_frame" / f"{frame['frameNumber']:06d}.ids.raw" for frame in frames]
            for path in rawPaths:
                path.touch()
            unionIdsPath = stagingDirectory / "union_ids.raw"
            unionCountsPath = stagingDirectory / "union_counts.raw"
            classCounts = np.zeros((len(frames), len(PointCloudVisibility.CLASS_NAMES)), dtype=np.uint64)
            overlayIndices = set((0, len(frames)//2, len(frames)-1))
            pixelClasses = {index: np.zeros((frames[index]["height"], frames[index]["width"]), dtype=np.uint8)
                            for index in overlayIndices}
            previewPoints, previewViews, previewCounts = [], [], []
            previewStride = max(1, math.ceil(len(vertices)/self.parameters["previewPointCount"]))
            writer = BinaryPointCloudWriter(stagingDirectory / "visible_reference.ply", vertices.dtype)
            with unionIdsPath.open("wb") as unionIdsFile, unionCountsPath.open("wb") as unionCountsFile:
                for start in range(0, len(vertices), self.parameters["pointChunkSize"]):
                    records = vertices[start:start+self.parameters["pointChunkSize"]]
                    points = np.column_stack([records[axis] for axis in ("x", "y", "z")]).astype(np.float64)
                    sourceIds = np.arange(start, start+len(records), dtype=np.uint64)
                    supportCounts = np.zeros(len(records), dtype=np.uint32)
                    previewLocalIds = np.flatnonzero(sourceIds % previewStride == 0)
                    previewMembership = np.zeros((len(previewLocalIds), len(frames)), dtype=bool)
                    for frameIndex, geometry in enumerate(geometries):
                        visibility = self.visibilityTest.classifyWorldPoints(points, geometry)
                        mask = visibility["visibleMask"]
                        supportCounts[mask] += 1
                        classCounts[frameIndex] += visibility["counts"].astype(np.uint64)
                        with rawPaths[frameIndex].open("ab") as frameIdsFile:
                            sourceIds[mask].tofile(frameIdsFile)
                        previewMembership[:, frameIndex] = mask[previewLocalIds]
                        if frameIndex in overlayIndices:
                            inImage = visibility["pixelIndices"] >= 0
                            # Visible points take priority over background points
                            # projecting to the same pixel in a diagnostic image.
                            np.maximum.at(pixelClasses[frameIndex].reshape(-1), visibility["pixelIndices"][inImage],
                                          visibility["classification"][inImage])
                    keep = supportCounts >= minVisibleFrameCount
                    writer.writePoints(records[keep])
                    sourceIds[keep].tofile(unionIdsFile)
                    supportCounts[keep].tofile(unionCountsFile)
                    previewKeep = supportCounts[previewLocalIds] >= minVisibleFrameCount
                    for localIndex, membership in zip(previewLocalIds[previewKeep], previewMembership[previewKeep]):
                        previewPoints.append(points[localIndex].tolist())
                        previewViews.append(np.flatnonzero(membership).tolist())
                        previewCounts.append(int(supportCounts[localIndex]))
                    if (start//self.parameters["pointChunkSize"]+1) % 10 == 0 or start+len(records) == len(vertices):
                        print(f"Visibility: {start+len(records):,}/{len(vertices):,} source points checked", flush=True)
            writer.close()
            unionCount = writer.pointCount
            BinaryPointCloudWriter.finalizeArray(unionIdsPath, stagingDirectory / "source_point_ids.npy", "<u8", unionCount)
            BinaryPointCloudWriter.finalizeArray(unionCountsPath, stagingDirectory / "visible_frame_counts.npy", "<u4", unionCount)
            frameViews = []
            for frameIndex, frame in enumerate(frames):
                pointCount = int(classCounts[frameIndex, PointCloudVisibility.VISIBLE])
                pointIdsFilePath = f"per_frame/{frame['frameNumber']:06d}_visible_point_ids.npy"
                BinaryPointCloudWriter.finalizeArray(rawPaths[frameIndex], stagingDirectory / pointIdsFilePath, "<u8", pointCount)
                pointCloudFilePath = None
                if exportPerFramePointClouds:
                    pointCloudFilePath = f"per_frame/{frame['frameNumber']:06d}_visible.ply"
                    BinaryPointCloudWriter.exportIndexedPoints(sourceCloudPath, stagingDirectory / pointIdsFilePath,
                                                               stagingDirectory / pointCloudFilePath, self.parameters["pointChunkSize"])
                overlayFilePath = None
                if frameIndex in overlayIndices:
                    overlayFilePath = f"overlays/{frame['frameNumber']:06d}.jpg"
                    image = cv2.imread(str(dataset.resolveDatasetPath(frame["rgbFilePath"])))
                    if image is None:
                        raise ValueError("Cannot read source image for visibility overlay.")
                    palette = np.array([[0, 0, 0], [0, 210, 255], [80, 80, 235], [220, 60, 210], [70, 220, 60], [0, 0, 0]], dtype=np.uint8)
                    marked = pixelClasses[frameIndex] > 0
                    blended = cv2.addWeighted(image, .5, palette[pixelClasses[frameIndex]], .5, 0)
                    image[marked] = blended[marked]
                    if not cv2.imwrite(str(stagingDirectory / overlayFilePath), image):
                        raise OSError("Visibility overlay export failed.")
                frameViews.append({"frameNumber": frame["frameNumber"], "cameraId": frame.get("cameraId"),
                                   **mediaHashes[frameIndex],
                                   "visiblePointCount": pointCount, "pointIdsFilePath": pointIdsFilePath,
                                   "pointCloudFilePath": pointCloudFilePath, "overlayFilePath": overlayFilePath,
                                   "classificationCounts": {name: int(count) for name, count in zip(PointCloudVisibility.CLASS_NAMES, classCounts[frameIndex])}})
            currentStat = sourceCloudPath.stat()
            if (sourceStat.st_size, sourceStat.st_mtime_ns) != (currentStat.st_size, currentStat.st_mtime_ns):
                raise ValueError("Source cloud changed during extraction.")
            manifest = {"schemaVersion": 1, "algorithm": "reference_depth_surface_consistency_v1",
                        "sourceDatasetDirectory": os.path.relpath(dataset.datasetDirectory, outputDirectory),
                        "sourceDatasetManifestSha256": self.hashFile(dataset.datasetDirectory / "dataset.json"),
                        "sourceFrameIndexSha256": self.hashFile(dataset.resolveDatasetPath(dataset.manifest["framesFilePath"])),
                        "selectionManifest": selectionProvenance,
                        "sourceCloudKey": sourceCloudKey, "sourceCloudFilePath": os.path.relpath(sourceCloudPath, outputDirectory),
                        "sourceCloudSha256": sourceHash, "sourcePointCount": len(vertices),
                        "independentGroundTruth": True, "coordinateFrame": cloud["coordinateFrame"], "units": "meters",
                        "parameters": {**self.parameters, "minVisibleFrameCount": minVisibleFrameCount,
                                       "exportPerFramePointClouds": exportPerFramePointClouds},
                        "samplingRule": "nearest pixel, half-open pixel footprints; depth holes unknown; no inpainting",
                        "combinedView": {"pointCloudFilePath": "visible_reference.ply", "pointCount": unionCount,
                                         "sourcePointIdsFilePath": "source_point_ids.npy", "visibleFrameCountsFilePath": "visible_frame_counts.npy"},
                        "frames": frameViews}
            (stagingDirectory / "visibility_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            (stagingDirectory / "frame_visibility.jsonl").write_text("".join(json.dumps(view)+"\n" for view in frameViews))
            self.writePreview(stagingDirectory, frames, frameViews, previewPoints, previewViews, previewCounts, unionCount)
            if outputDirectory.exists():
                raise FileExistsError(outputDirectory)
            stagingDirectory.rename(outputDirectory)
        except BaseException:
            if writer is not None:
                writer.close()
            shutil.rmtree(stagingDirectory)
            raise
        print(f"Visible reference: {unionCount:,}/{len(vertices):,} source points across {len(frames)} frames -> {outputDirectory}", flush=True)
        return {"outputDirectory": str(outputDirectory), **manifest}

    @staticmethod
    def writePreview(directory, frames, frameViews, points, views, counts, totalPointCount):
        """Write a dependency-free interactive inspection preview, not an evaluator."""
        cameras = []
        for frame in frames:
            pose = np.asarray(frame["cameraToWorldMatrix"])
            cameras.append({"frameNumber": frame["frameNumber"], "position": pose[:3, 3].tolist(),
                            "forward": (pose[:3, 2]/np.linalg.norm(pose[:3, 2])).tolist()})
        payload = json.dumps({"points": points, "views": views, "counts": counts, "cameras": cameras,
                              "frames": frameViews, "pointCount": totalPointCount}, separators=(",", ":")).replace("</", "<\\/")
        templatePath = Path(__file__).resolve().parents[1] / "Docs/visibility_preview_template.html"
        (directory / "index.html").write_text(templatePath.read_text().replace("__PREVIEW_DATA__", payload))
