"""Validate the bundled images, depth, cameras, PLYs and provenance offline."""

from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image

from Helpers.camera_parallax_geometry import CameraParallaxGeometry as Geometry
from Helpers.point_cloud_exporter import PointCloudExporter
from Helpers.replica_cad_scene_downloader import ReplicaCadSceneDownloader
from sample_config import BASE_DIR, DATASET_DIR, OUTPUT_DIR, SELECTED_VIEWS_PATH


def readColoredPly(filePath):
    with Path(filePath).open("rb") as source:
        header, count = [], None
        for _ in range(40):
            line = source.readline().decode("ascii").strip()
            header.append(line)
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            if line == "end_header":
                break
        if count is None or "format binary_little_endian 1.0" not in header or header[-1] != "end_header":
            raise ValueError(f"Unexpected PLY header: {filePath}")
        data = source.read()
    if len(data) != count * PointCloudExporter.vertexDtype.itemsize:
        raise ValueError(f"PLY length mismatch: {filePath}")
    vertices = np.frombuffer(data, dtype=PointCloudExporter.vertexDtype)
    points = np.column_stack([vertices[name] for name in ("x", "y", "z")])
    colors = np.column_stack([vertices[name] for name in ("red", "green", "blue")])
    if not np.isfinite(points).all():
        raise ValueError(f"Nonfinite points: {filePath}")
    return points, colors


def validateExamples(outputDir=OUTPUT_DIR):
    outputDir = Path(outputDir)
    experiment = json.loads((outputDir / "experiment_manifest.json").read_text())
    sourceViews = {view["id"]: view for view in json.loads(SELECTED_VIEWS_PATH.read_text())["views"]}
    if len(experiment["examples"]) != 5:
        raise ValueError("Expected five example starting views.")
    dataset = json.loads((DATASET_DIR / "download_manifest.json").read_text())
    for entry in dataset["files"]:
        if not ReplicaCadSceneDownloader.verifyAsset(DATASET_DIR / entry["path"], entry):
            raise ValueError(f"Scene asset failed its source hash check: {entry['path']}")
    frameCount = 0
    for example in experiment["examples"]:
        identifier = example["viewId"]
        viewDir = outputDir / identifier
        referenceBytes = (viewDir / "reference/rgb.png").read_bytes()
        referenceHash = hashlib.sha256(referenceBytes).digest()
        allVisibilityMasks, referenceRotations = [], None
        referencePoints, _ = readColoredPly(viewDir / "reference/ground_truth.ply")
        if not len(referencePoints):
            raise ValueError("Reference cloud is empty.")
        with np.load(BASE_DIR / sourceViews[identifier]["startingCamera"]) as sourceCamera:
            expectedFirstPose = sourceCamera["camera_to_world_cv"].copy()
        for condition in example["conditions"]:
            conditionDir = viewDir / condition["path"]
            metadata = json.loads((conditionDir / "manifest.json").read_text())
            with np.load(conditionDir / "cameras.npz") as camera:
                intrinsics = camera["intrinsics"].copy()
                poses = camera["camera_to_world_cv"].copy()
                np.testing.assert_allclose(camera["world_to_camera_cv"] @ poses, np.tile(np.eye(4), (10, 1, 1)), atol=1e-6)
            if poses.shape != (10, 4, 4):
                raise ValueError("Expected ten 4x4 camera poses.")
            np.testing.assert_allclose(poses[0], expectedFirstPose, atol=2e-6)
            if referenceRotations is None:
                referenceRotations = poses[:, :3, :3].copy()
            np.testing.assert_allclose(poses[:, :3, :3], referenceRotations, atol=1e-6)
            baseline = np.linalg.norm(poses[:, None, :3, 3] - poses[None, :, :3, 3], axis=-1).max()
            if abs(baseline - condition["baselineMeters"]) > 2e-6:
                raise ValueError("Camera trajectory baseline mismatch.")
            if hashlib.sha256((conditionDir / "rgb/00.png").read_bytes()).digest() != referenceHash:
                raise ValueError("Starting images differ between conditions.")
            if len(list((conditionDir / "rgb").glob("*.png"))) != 10 or len(list((conditionDir / "depth").glob("*.npz"))) != 10:
                raise ValueError("Expected ten RGB/depth files per condition.")
            with np.load(conditionDir / "ground_truth_points.npz") as cloud:
                points, colors = cloud["points"], cloud["colors"]
                sourceFrames, pixels = cloud["source_frame"], cloud["pixel_uv"]
                mergedPoints, mergedColors = readColoredPly(conditionDir / "ground_truth_merged.ply")
                np.testing.assert_array_equal(mergedPoints, points)
                np.testing.assert_array_equal(mergedColors, colors)
                for frame in metadata["frames"]:
                    index = frame["index"]
                    with Image.open(conditionDir / frame["rgb"]) as image:
                        if image.size != (experiment["width"], experiment["height"]) or image.mode != "RGB":
                            raise ValueError("Unexpected RGB dimensions/type.")
                        rgb = np.array(image)
                    with np.load(conditionDir / frame["depth"]) as source:
                        depth = source["depth"]
                    if depth.shape != (experiment["height"], experiment["width"]) or depth.dtype != np.float32 or not np.isfinite(depth).all():
                        raise ValueError("Unexpected depth array.")
                    if (depth > 0).mean() < .95:
                        raise ValueError("Insufficient valid depth coverage.")
                    expectedPoints, valid = Geometry.unprojectDepth(depth, intrinsics, poses[index], experiment["pointCloudPixelStride"])
                    pointMask = sourceFrames == index
                    np.testing.assert_allclose(points[pointMask], expectedPoints[valid], atol=3e-6)
                    framePoints, frameColors = readColoredPly(conditionDir / frame["pointCloud"])
                    np.testing.assert_array_equal(framePoints, points[pointMask])
                    np.testing.assert_array_equal(frameColors, colors[pointMask])
                    pixelCoordinates = pixels[pointMask]
                    rows, columns = np.mgrid[0:depth.shape[0]:experiment["pointCloudPixelStride"],
                                            0:depth.shape[1]:experiment["pointCloudPixelStride"]]
                    np.testing.assert_array_equal(pixelCoordinates, np.column_stack((columns.ravel(), rows.ravel()))[valid])
                    np.testing.assert_array_equal(colors[pointMask], rgb[pixelCoordinates[:, 1], pixelCoordinates[:, 0]])
                    if frame["referenceVisibleFraction"] < .65:
                        raise ValueError("Reference visibility below threshold.")
                    if condition["baselineMeters"] == 0 and frame["triangulationAngleDegreesP90"] > 1e-8:
                        raise ValueError("Nonzero triangulation angle in the rotation-only condition.")
                    frameCount += 1
            with np.load(conditionDir / "reference_visibility_masks.npz") as source:
                allVisibilityMasks.extend(source["masks"])
        with np.load(viewDir / "shared_reference_mask.npz") as source:
            sharedMask = source["mask"]
        np.testing.assert_array_equal(sharedMask, np.logical_and.reduce(allVisibilityMasks))
        sharedPoints, _ = readColoredPly(viewDir / "shared_reference_points.ply")
        if len(sharedPoints) != sharedMask.sum():
            raise ValueError("Shared cloud and mask counts differ.")
        print(f"{identifier}: {len(example['conditions'])} baselines, {example['sharedReferenceFraction']:.1%} shared reference visibility")
    expected = len(experiment["examples"]) * len(experiment["baselineLevelsMeters"]) * 10
    if frameCount != expected:
        raise ValueError("Unexpected total image count.")
    print(f"Validated {frameCount} RGB-D frames, their per-frame/merged colored clouds, and source asset hashes.")


if __name__ == "__main__":
    validateExamples()
