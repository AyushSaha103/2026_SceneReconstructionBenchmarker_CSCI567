"""Combined ETH3D target-overlap sampling and reference-cloud view association."""

import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

from Helpers.rgbd_frame_dataset import RgbdFrameDataset
from Helpers.roma_frame_overlap_sampler import RomaFrameOverlapSampler


class Eth3dFrameSampler:
    def __init__(self, normalizedDatasetRoot, overlapScorer, pointCloudExtractor, *, repositoryRoot=None):
        # Anchor user paths to the checkout, so launching from another directory
        # cannot silently select a different dataset or output location.
        self.repositoryRoot = (Path(repositoryRoot).resolve() if repositoryRoot is not None
                               else Path(__file__).resolve().parents[2])
        self.normalizedDatasetRoot = (self.repositoryRoot / normalizedDatasetRoot).resolve()
        self.overlapScorer = overlapScorer
        self.pointCloudExtractor = pointCloudExtractor

    def resolveDatasetDirectory(self, dataset):
        """Accept a scene name or a path relative to the repository root."""
        requested = self.repositoryRoot / dataset
        if requested.is_dir():
            directory = requested.resolve()
        else:
            catalog = json.loads((self.normalizedDatasetRoot / "catalog.json").read_text())
            sceneNames = [scene["sceneName"] for scene in catalog["scenes"]]
            if str(dataset) not in sceneNames:
                raise ValueError(f"Unknown dataset {dataset!r}. Available ETH3D scenes: {', '.join(sceneNames)}")
            directory = self.normalizedDatasetRoot / str(dataset)
        if (directory / "scene.json").is_file():
            scene = json.loads((directory / "scene.json").read_text())
            if len(scene["streams"]) != 1:
                raise ValueError("Choose one camera dataset; scene contains multiple streams.")
            directory = directory / scene["streams"][0]["datasetDirectory"]
        if not (directory / "dataset.json").is_file():
            raise ValueError(f"No normalized camera dataset found at {directory}")
        manifest = json.loads((directory / "dataset.json").read_text())
        if manifest.get("worldCoordinateFrame") != "eth3d_scene_world" or not isinstance(manifest.get("cameraId"), int):
            raise ValueError("This deliverable expects one normalized ETH3D camera dataset.")
        return directory.resolve()

    def sampleFramesWithPointCloudViews(self, dataset, targetOverlap, outputDirectory,
                                        overlapTolerance=0.03, requireTargetTolerance=True,
                                        maxSourceFrameCount=None, sourceCloudKey="evaluationPointCloud",
                                        minVisibleFrameCount=1, exportPerFramePointClouds=False):
        """Return a manifest linking each sampled RGB/depth/calibration to its GT view.

        A strict request means measured adjacent selected-frame overlaps must
        lie within target +/- tolerance. Discrete input frames may yield a small
        set; achieved values, rejected candidates and trailing frames remain in
        the selection audit. No undefined measurement is treated as zero.
        """
        datasetDirectory = self.resolveDatasetDirectory(dataset)
        frameDataset = RgbdFrameDataset(datasetDirectory)
        outputDirectory = (self.repositoryRoot / outputDirectory).resolve()
        if outputDirectory.exists():
            raise FileExistsError(f"Choose a new experiment output folder: {outputDirectory}")
        outputDirectory.parent.mkdir(parents=True, exist_ok=True)
        stagingDirectory = Path(tempfile.mkdtemp(prefix=f".{outputDirectory.name}_", dir=outputDirectory.parent))
        try:
            sampler = RomaFrameOverlapSampler(self.overlapScorer)
            selection = sampler.sampleDatasetFrames(frameDataset, stagingDirectory / "selection", targetOverlap,
                                                    overlapTolerance, maxSourceFrameCount, requireTargetTolerance)
            visibility = self.pointCloudExtractor.extractSelectedFrameViews(
                stagingDirectory / "selection/selected_frames.json", stagingDirectory / "visible_reference",
                sourceCloudKey, minVisibleFrameCount, exportPerFramePointClouds)
            viewsByNumber = {view["frameNumber"]: view for view in visibility["frames"]}
            cloudPath = frameDataset.resolveDatasetPath(frameDataset.manifest[sourceCloudKey]["filePath"])
            rows = []
            for selected in selection["selectedFrames"]:
                frame = selected["frameRecord"]
                view = viewsByNumber[frame["frameNumber"]]
                pair = selected["incomingPairMeasurement"]
                rows.append({"frameNumber": frame["frameNumber"], "cameraId": frame["cameraId"],
                             "timestampNs": frame["timestampNs"], "timestampSeconds": frame["timestampSeconds"],
                             "width": frame["width"], "height": frame["height"],
                             "rgbFilePath": "selection/" + selected["rgbFilePath"],
                             "depthFilePath": os.path.relpath(frameDataset.resolveDatasetPath(frame["depthFilePath"]), outputDirectory),
                             "intrinsicsMatrix": frame["intrinsicsMatrix"], "cameraToWorldMatrix": frame["cameraToWorldMatrix"],
                             "worldToCameraMatrix": frame["worldToCameraMatrix"],
                             "incomingOverlap": pair["overlap"] if pair else None,
                             "withinTargetTolerance": selected["withinTargetTolerance"],
                             "visiblePointCount": view["visiblePointCount"],
                             "sourceCloudFilePath": os.path.relpath(cloudPath, outputDirectory),
                             "visiblePointIdsFilePath": "visible_reference/" + view["pointIdsFilePath"],
                             "visiblePointCloudFilePath": "visible_reference/" + view["pointCloudFilePath"] if view["pointCloudFilePath"] else None,
                             "visibilityOverlayFilePath": "visible_reference/" + view["overlayFilePath"] if view["overlayFilePath"] else None})
            if requireTargetTolerance and any(row["withinTargetTolerance"] is False for row in rows):
                raise ValueError("Strict sampler selected an out-of-tolerance pair.")
            with (stagingDirectory / "sampled_frames.csv").open("w", newline="") as csvFile:
                writer = csv.DictWriter(csvFile, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value
                                     for key, value in row.items()})
            (stagingDirectory / "sampled_frames.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
            manifest = {"schemaVersion": 1, "datasetName": frameDataset.manifest["datasetName"],
                        "sourceDatasetDirectory": os.path.relpath(datasetDirectory, outputDirectory),
                        "targetOverlap": targetOverlap, "overlapTolerance": overlapTolerance,
                        "requireTargetTolerance": requireTargetTolerance,
                        "selectedFrameCount": len(rows), "hasMultipleFrames": len(rows) >= 2,
                        "samplingStatus": ("insufficient_matched_frames" if len(rows) < 2 else
                                           "within_tolerance" if all(row["withinTargetTolerance"] for row in rows[1:]) else "approximate"),
                        "selectedFrames": rows, "frameTableFilePath": "sampled_frames.csv",
                        "frameIndexFilePath": "sampled_frames.jsonl",
                        "selectionManifestFilePath": "selection/selected_frames.json",
                        "pairAuditFilePath": "selection/pair_scores.jsonl",
                        "visibilityManifestFilePath": "visible_reference/visibility_manifest.json",
                        "visibilityPreviewFilePath": "visible_reference/index.html",
                        "sourceCloudSha256": visibility["sourceCloudSha256"],
                        "coordinateFrame": visibility["coordinateFrame"], "units": "meters",
                        "combinedView": {key: "visible_reference/"+value if key.endswith("FilePath") else value
                                         for key, value in visibility["combinedView"].items()}}
            (stagingDirectory / "sampled_frames.json").write_text(json.dumps(manifest, indent=2) + "\n")
            (stagingDirectory / "README.md").write_text(
                f"# {manifest['datasetName']}: target overlap {targetOverlap:g}\n\n"
                f"Selected {len(rows)} frames at tolerance +/-{overlapTolerance:g}. Strict tolerance: {requireTargetTolerance}.\n\n"
                "Open [visibility preview](visible_reference/index.html) for the combined and per-frame downsampled cloud views.\n\n"
                "- [Frame table](sampled_frames.csv): RGB/depth/calibration, achieved incoming overlap and point-view associations.\n"
                "- [Frame manifest](sampled_frames.json): machine-readable entry point.\n"
                "- [Combined full reference](visible_reference/visible_reference.ply): visible source points in unchanged scene coordinates.\n\n"
                "Per-frame views are represented by the source cloud plus exact source point ID arrays. Optional per-frame PLY export is configurable.\n"
                "All paths are relative to the file's documented owning folder. The source dataset must travel with the deliverable.\n")
            if outputDirectory.exists():
                raise FileExistsError(outputDirectory)
            stagingDirectory.rename(outputDirectory)
        except BaseException:
            shutil.rmtree(stagingDirectory)
            raise
        print(f"Sampled frame/view table: {outputDirectory / 'sampled_frames.csv'}", flush=True)
        return {"outputDirectory": str(outputDirectory), **manifest}
