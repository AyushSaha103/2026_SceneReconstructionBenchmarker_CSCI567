"""Render frozen starting cameras and export portable RGB-D/point-cloud examples."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import platform
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .camera_parallax_geometry import CameraParallaxGeometry as Geometry
from .point_cloud_exporter import PointCloudExporter as Clouds
from .replica_cad_parallax_renderer import ReplicaCadParallaxRenderer


class TeamExampleRenderer:
    @classmethod
    def renderSelectedExamples(cls, config):
        outputDir = Path(config.OUTPUT_DIR)
        if outputDir.exists():
            raise FileExistsError(f"Choose a fresh OUTPUT_DIR in sample_config.py; preserving {outputDir}")
        levels = tuple(config.BASELINE_LEVELS_METERS)
        if (len(set(levels)) != len(levels) or min(levels) != 0 or max(levels) != 1
                or not np.isfinite(levels).all() or any(abs(value * 1000 - round(value * 1000)) > 1e-6 for value in levels)):
            raise ValueError("Use distinct finite millimeter baselines spanning exactly 0 to 1 meter.")
        if min(config.POINT_CLOUD_PIXEL_STRIDE, config.VISIBILITY_PIXEL_STRIDE) < 1:
            raise ValueError("Sampling strides must be positive.")
        source = json.loads(config.SELECTED_VIEWS_PATH.read_text())
        dataset = json.loads((config.DATASET_DIR / "download_manifest.json").read_text())
        temporary = Path(tempfile.mkdtemp(prefix=f".{outputDir.name}.", suffix=".staging", dir=outputDir.parent))
        try:
            examples, summary = [], []
            for viewIndex, view in enumerate(source["views"]):
                renderer = ReplicaCadParallaxRenderer(config.DATASET_DIR, view["scene"], config.IMAGE_WIDTH,
                                                      config.IMAGE_HEIGHT, config.HORIZONTAL_FOV_DEGREES,
                                                      config.RANDOM_SEED + viewIndex)
                try:
                    record, rows = cls.renderOneView(renderer, view, config, temporary / view["id"])
                    examples.append(record); summary.extend(rows)
                finally:
                    renderer.close()
            with (temporary / "sampling_summary.csv").open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(summary[0]))
                writer.writeheader(); writer.writerows(summary)
            import habitat_sim
            manifest = {"schemaVersion": 1, "dataset": {"repository": dataset["repository"],
                        "resolvedCommit": dataset["resolvedCommit"], "selectedScenes": dataset["selectedScenes"]},
                        "examples": examples, "imageCountPerCondition": 10, "baselineLevelsMeters": list(levels),
                        "width": config.IMAGE_WIDTH, "height": config.IMAGE_HEIGHT,
                        "horizontalFovDegrees": config.HORIZONTAL_FOV_DEGREES,
                        "yawSweepDegrees": config.YAW_SWEEP_DEGREES,
                        "pointCloudPixelStride": config.POINT_CLOUD_PIXEL_STRIDE,
                        "visibilityPixelStride": config.VISIBILITY_PIXEL_STRIDE,
                        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                                    "habitatSim": habitat_sim.__version__},
                        "pointCloudType": "Ground truth from rendered mesh depth; not VGGT predictions.",
                        "coordinateConvention": "Right-handed Habitat world, +Y up, meters. CV cameras: right/down/forward.",
                        "design": "Frozen first camera and yaw sequence across conditions. Straight initial-camera-right translation; total baseline is first-to-last travel. No physics stepping."}
            (temporary / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            cls.createOverview(examples, temporary)
            cls.createHtmlIndex(examples, temporary)
            temporary.rename(outputDir)
        except BaseException:
            shutil.rmtree(temporary)
            raise
        print(f"Examples complete: {outputDir}", flush=True)

    @classmethod
    def renderOneView(cls, renderer, view, config, viewDir):
        viewDir.mkdir()
        anchor = view["anchor"]
        largestPoses = Geometry.buildCameraPoses(anchor["position"], anchor["yawDegrees"],
                                                anchor["pitchDegrees"], 1, config.YAW_SWEEP_DEGREES)
        if not all(renderer.simulator.pathfinder.is_navigable(pose[:3, 3] - [0, 1.5, 0]) for pose in largestPoses):
            raise RuntimeError(f"One-meter path is no longer navigable for {view['id']}.")
        largestCaptures = [renderer.captureCameraPose(pose) for pose in largestPoses]
        referenceRgb, referenceDepth, referencePose = largestCaptures[0]
        referencePoseCv = referencePose @ Geometry.habitatFromCv
        with np.load(config.BASE_DIR / view["startingCamera"]) as sourceCamera:
            np.testing.assert_allclose(referencePose, sourceCamera["camera_to_world_habitat"], atol=2e-6)
        with Image.open(config.BASE_DIR / view["startingImage"]) as sourceImage:
            sameStartingImage = bool(np.array_equal(np.asarray(sourceImage), referenceRgb))
        referenceDir = viewDir / "reference"
        referenceDir.mkdir()
        Image.fromarray(referenceRgb).save(referenceDir / "rgb.png")
        np.savez_compressed(referenceDir / "depth.npz", depth=referenceDepth)
        np.savez_compressed(referenceDir / "camera.npz", intrinsics=renderer.intrinsics,
                            camera_to_world_cv=referencePoseCv, world_to_camera_cv=np.linalg.inv(referencePoseCv))
        Clouds.exportFrameCloud(referenceRgb, referenceDepth, renderer.intrinsics, referencePoseCv,
                                config.POINT_CLOUD_PIXEL_STRIDE, referenceDir / "ground_truth.ply")
        commonMask = referenceDepth[::config.VISIBILITY_PIXEL_STRIDE, ::config.VISIBILITY_PIXEL_STRIDE] > 0
        conditions, summary, previewData = [], [], []
        for baseline in config.BASELINE_LEVELS_METERS:
            name = f"baseline_{round(baseline * 1000):04d}mm"
            conditionDir = viewDir / name
            for child in ("rgb", "depth", "point_clouds"):
                (conditionDir / child).mkdir(parents=True)
            poses = Geometry.buildCameraPoses(anchor["position"], anchor["yawDegrees"], anchor["pitchDegrees"],
                                              baseline, config.YAW_SWEEP_DEGREES)
            captures = largestCaptures if baseline == 1 else [largestCaptures[0] if index == 0
                        else renderer.captureCameraPose(pose) for index, pose in enumerate(poses)]
            actualPoses = np.array([capture[2] for capture in captures])
            cvPoses = actualPoses @ Geometry.habitatFromCv
            np.savez_compressed(conditionDir / "cameras.npz", intrinsics=renderer.intrinsics,
                                camera_to_world_cv=cvPoses, world_to_camera_cv=np.linalg.inv(cvPoses),
                                camera_to_world_habitat=actualPoses)
            masks, frames, mergedPoints, mergedColors, mergedPixels, frameIndices = [], [], [], [], [], []
            for index, (rgb, depth, actualPose) in enumerate(captures):
                validDepth = depth[depth > 0]
                if len(validDepth) < .95 * depth.size or np.percentile(validDepth, 5) < .35:
                    raise RuntimeError(f"Camera intersects or approaches geometry in {view['id']}/{name}/{index}.")
                visible, metrics = Geometry.measureReferenceVisibility(referenceDepth, depth, renderer.intrinsics,
                    referencePoseCv, cvPoses[index], config.VISIBILITY_PIXEL_STRIDE)
                if metrics["referenceVisibleFraction"] < config.MINIMUM_REFERENCE_VISIBLE_FRACTION:
                    raise RuntimeError(f"Insufficient reference visibility in {view['id']}/{name}/{index}.")
                masks.append(visible); commonMask &= visible
                rgbPath, depthPath, cloudPath = f"rgb/{index:02d}.png", f"depth/{index:02d}.npz", f"point_clouds/{index:02d}.ply"
                Image.fromarray(rgb).save(conditionDir / rgbPath)
                np.savez_compressed(conditionDir / depthPath, depth=depth)
                points, colors, pixels = Clouds.exportFrameCloud(rgb, depth, renderer.intrinsics, cvPoses[index],
                    config.POINT_CLOUD_PIXEL_STRIDE, conditionDir / cloudPath)
                mergedPoints.append(points); mergedColors.append(colors); mergedPixels.append(pixels)
                frameIndices.append(np.full(len(points), index, dtype=np.uint8))
                frames.append({"index": index, "rgb": rgbPath, "depth": depthPath, "pointCloud": cloudPath,
                               "pointCount": len(points), **metrics})
                summary.append({"viewId": view["id"], "scene": view["scene"], "baselineMeters": baseline,
                                "frameIndex": index, **metrics})
            points, colors = np.concatenate(mergedPoints), np.concatenate(mergedColors)
            Clouds.writeColoredPly(conditionDir / "ground_truth_merged.ply", points, colors)
            np.savez_compressed(conditionDir / "ground_truth_points.npz", points=points, colors=colors,
                                source_frame=np.concatenate(frameIndices), pixel_uv=np.concatenate(mergedPixels))
            np.savez_compressed(conditionDir / "reference_visibility_masks.npz", masks=np.array(masks))
            actualBaseline = float(np.linalg.norm(actualPoses[:, None, :3, 3] - actualPoses[None, :, :3, 3], axis=-1).max())
            if abs(actualBaseline - baseline) > 2e-6:
                raise RuntimeError("Actual and requested baselines disagree.")
            manifest = {"schemaVersion": 1, "viewId": view["id"], "scene": view["scene"], "anchor": anchor,
                        "imageCount": 10, "baselineMeters": baseline, "actualMaxPairBaselineMeters": actualBaseline,
                        "yawSweepDegrees": config.YAW_SWEEP_DEGREES, "width": config.IMAGE_WIDTH, "height": config.IMAGE_HEIGHT,
                        "cameras": "cameras.npz", "intrinsics": renderer.intrinsics.tolist(), "frames": frames,
                        "depthConvention": "Optical-axis Z in meters, float32; zero invalid. NPZ key: depth.",
                        "pointClouds": {"merged": "ground_truth_merged.ply", "arraysWithProvenance": "ground_truth_points.npz",
                                        "pixelStride": config.POINT_CLOUD_PIXEL_STRIDE,
                                        "definition": "Concatenated per-frame GT visible-surface samples; duplicates retained, no voxel fusion or hidden-surface completion."},
                        "visibility": {"pixelStride": config.VISIBILITY_PIXEL_STRIDE, "absoluteDepthToleranceMeters": .03,
                                       "relativeDepthTolerance": .01, "definition": "Starting-view samples reprojected into target and checked against target depth."}}
            (conditionDir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            renderer.createContactSheet(captures, baseline, conditionDir / "contact_sheet.jpg")
            conditions.append({"path": name, "baselineMeters": baseline, "pointCount": len(points),
                               "minimumReferenceVisibleFraction": min(frame["referenceVisibleFraction"] for frame in frames),
                               "endpointMedianTriangulationAngleDegrees": frames[-1]["triangulationAngleDegreesMedian"]})
            previewData.append((conditionDir, points, colors, cvPoses, baseline))
            print(f"{view['id']}/{name}: 10 RGB-D frames, {len(points):,} cloud points", flush=True)
        validReference = referenceDepth[::config.VISIBILITY_PIXEL_STRIDE, ::config.VISIBILITY_PIXEL_STRIDE] > 0
        commonFraction = float(commonMask.sum() / validReference.sum())
        if commonFraction < config.MINIMUM_SHARED_REFERENCE_FRACTION:
            raise RuntimeError(f"Insufficient shared surfaces for {view['id']}.")
        np.savez_compressed(viewDir / "shared_reference_mask.npz", mask=commonMask)
        referencePoints, _ = Geometry.unprojectDepth(referenceDepth, renderer.intrinsics, referencePoseCv,
                                                    config.VISIBILITY_PIXEL_STRIDE)
        referenceColors = referenceRgb[::config.VISIBILITY_PIXEL_STRIDE, ::config.VISIBILITY_PIXEL_STRIDE].reshape(-1, 3)
        Clouds.writeColoredPly(viewDir / "shared_reference_points.ply", referencePoints[commonMask.ravel()],
                               referenceColors[commonMask.ravel()])
        allPoints = np.concatenate([item[1] for item in previewData])
        cameraPoints = (allPoints - referencePoseCv[:3, 3]) @ referencePoseCv[:3, :3]
        plotPoints = cameraPoints[:, [0, 2, 1]] * [1, 1, -1]
        bounds = np.array([np.percentile(plotPoints, 1, axis=0), np.percentile(plotPoints, 99, axis=0)])
        cameraCenters = np.concatenate([item[3][:, :3, 3] for item in previewData])
        cameraCenters = (cameraCenters - referencePoseCv[:3, 3]) @ referencePoseCv[:3, :3]
        cameraCenters = cameraCenters[:, [0, 2, 1]] * [1, 1, -1]
        bounds[0] = np.minimum(bounds[0], cameraCenters.min(axis=0) - .3)
        bounds[1] = np.maximum(bounds[1], cameraCenters.max(axis=0) + .3)
        for conditionDir, points, colors, poses, baseline in previewData:
            Clouds.saveCloudPreview(points, colors, referencePoseCv, poses, conditionDir / "point_cloud_preview.png",
                                     f"{view['id']} | total translation {baseline:g} m", bounds)
        record = {"viewId": view["id"], "scene": view["scene"], "anchor": anchor, "conditions": conditions,
                  "sourceStartingImageMatchesExactly": sameStartingImage, "sharedReferenceFraction": commonFraction,
                  "sharedReferencePointCount": int(commonMask.sum()), "sourcePoolId": view["poolId"]}
        (viewDir / "view_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        return record, summary

    @staticmethod
    def createOverview(examples, rootDir):
        sheet = Image.new("RGB", (3 * 530 + 12, 60 + 2 * 452), "#e9edf2")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 12), "Five frozen starting views | total translation 0 to 1 meter", fill="#172536",
                  font=ImageFont.load_default(size=24))
        for index, example in enumerate(examples):
            left, top = 12 + index % 3 * 530, 60 + index // 3 * 452
            with Image.open(rootDir / example["viewId"] / "reference/rgb.png") as image:
                sheet.paste(image, (left, top))
            draw.text((left + 4, top + 397), example["viewId"] + " | " + example["scene"], fill="#172536",
                      font=ImageFont.load_default(size=16))
            draw.text((left + 4, top + 421), f"All-condition shared visibility: {example['sharedReferenceFraction']:.1%}",
                      fill="#3d4b5b", font=ImageFont.load_default(size=14))
        sheet.save(rootDir / "starting_views.jpg", quality=94)

    @staticmethod
    def createHtmlIndex(examples, rootDir):
        sections = []
        for example in examples:
            identifier = example["viewId"]
            cards = []
            for condition in example["conditions"]:
                path = identifier + "/" + condition["path"]
                cards.append(f'<article><h3>{condition["baselineMeters"]:g} m total travel</h3>'
                             f'<a href="{path}/contact_sheet.jpg"><img src="{path}/contact_sheet.jpg" alt="Ten RGB views"></a>'
                             f'<a href="{path}/point_cloud_preview.png"><img src="{path}/point_cloud_preview.png" alt="Ground-truth cloud"></a>'
                             f'<p><a href="{path}/ground_truth_merged.ply">Colored cloud (PLY)</a> | '
                             f'<a href="{path}/manifest.json">Metadata</a></p></article>')
            sections.append(f'<section><h2>{identifier} | {html.escape(example["scene"])}</h2><div>{"".join(cards)}</div></section>')
        document = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                    '<title>ReplicaCAD parallax examples</title><style>body{font:16px system-ui;background:#edf1f5;color:#172536;margin:24px}'
                    'section>div{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}'
                    'article{background:white;padding:12px;border-radius:8px}img{width:100%;height:auto}h3{font-size:16px}</style>'
                    '<h1>Five starting views, five translation levels</h1><p>Ten images per set; matched 10-degree yaw sweep. '
                    'Clouds are ground truth from rendered depth, not VGGT predictions. Click an image to enlarge it.</p>'
                    '<p><a href="starting_views.jpg">Starting-view overview</a> | '
                    '<a href="experiment_manifest.json">Experiment manifest</a></p>' + ''.join(sections) + '</html>')
        (rootDir / "index.html").write_text(document)
