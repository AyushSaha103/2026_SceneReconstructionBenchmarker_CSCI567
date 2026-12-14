"""Static Habitat-Sim captures with matched poses and exact depth ground truth."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import platform
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from .camera_parallax_geometry import CameraParallaxGeometry as Geometry


class ReplicaCadParallaxRenderer:
    def __init__(self, datasetDir, sceneName, width, height, horizontalFovDegrees, seed):
        import habitat_sim

        self.habitat = habitat_sim
        self.sceneName = sceneName
        self.width, self.height = width, height
        self.intrinsics = Geometry.buildIntrinsics(width, height, horizontalFovDegrees)
        self.randomGenerator = np.random.default_rng(seed)
        configuration = habitat_sim.SimulatorConfiguration()
        configuration.scene_dataset_config_file = str(Path(datasetDir) / "replicaCAD_selected.scene_dataset_config.json")
        configuration.scene_id = sceneName
        configuration.enable_physics = True  # Required to load articulated furniture.
        sensors = []
        for name, sensorType in (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
            specification = habitat_sim.CameraSensorSpec()
            specification.uuid = name
            specification.sensor_type = sensorType
            specification.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
            specification.resolution = [height, width]
            specification.position = [0.0, 0.0, 0.0]
            specification.hfov = horizontalFovDegrees
            specification.near, specification.far = 0.05, 50.0
            sensors.append(specification)
        agentConfiguration = habitat_sim.agent.AgentConfiguration()
        agentConfiguration.sensor_specifications = sensors
        self.simulator = habitat_sim.Simulator(habitat_sim.Configuration(configuration, [agentConfiguration]))
        self.simulator.seed(seed)
        self.simulator.initialize_agent(0)
        self.projectionMatrix = np.array(self.simulator.get_agent(0)._sensors["rgb"].render_camera.projection_matrix)
        expectedFocalLengths = [self.projectionMatrix[0, 0] * width / 2,
                                self.projectionMatrix[1, 1] * height / 2]
        if not np.allclose(expectedFocalLengths, [self.intrinsics[0, 0], self.intrinsics[1, 1]], atol=1e-4):
            self.simulator.close()
            raise RuntimeError("Configured intrinsics disagree with the renderer's projection matrix.")
        # No physics stepping: all furniture, articulations and lighting stay fixed.
        if not self.simulator.pathfinder.is_loaded:
            self.simulator.close()
            raise RuntimeError(f"No navigation mesh loaded for {sceneName}.")

    def close(self):
        self.simulator.close()

    def captureCameraPose(self, cameraToWorldHabitat):
        import quaternion

        agentState = self.habitat.AgentState()
        agentState.position = cameraToWorldHabitat[:3, 3]
        agentState.rotation = quaternion.from_rotation_matrix(cameraToWorldHabitat[:3, :3])
        self.simulator.get_agent(0).set_state(agentState, reset_sensors=True)
        observations = self.simulator.get_sensor_observations()
        rgb = np.asarray(observations["rgb"][:, :, :3], dtype=np.uint8).copy()
        depth = np.asarray(observations["depth"], dtype=np.float32).copy()
        # Read back the actual sensor state; do not silently trust requested poses.
        sensorState = self.simulator.get_agent(0).get_state().sensor_states["rgb"]
        depthState = self.simulator.get_agent(0).get_state().sensor_states["depth"]
        if not np.allclose(sensorState.position, depthState.position, atol=1e-6):
            raise RuntimeError("RGB and depth camera positions differ.")
        if not np.allclose(quaternion.as_rotation_matrix(sensorState.rotation),
                           quaternion.as_rotation_matrix(depthState.rotation), atol=1e-6):
            raise RuntimeError("RGB and depth camera rotations differ.")
        actualPose = np.eye(4)
        actualPose[:3, :3] = quaternion.as_rotation_matrix(sensorState.rotation)
        actualPose[:3, 3] = sensorState.position
        if not np.allclose(actualPose, cameraToWorldHabitat, atol=2e-6):
            raise RuntimeError("Rendered camera transform differs from requested transform.")
        depth[~np.isfinite(depth) | (depth <= 0) | (depth >= 49.9)] = 0
        return rgb, depth, actualPose

    def chooseAnchor(self, maximumBaseline, cameraHeight, yawSweepDegrees, previousAnchors,
                     visibilityStride, minimumVisibleFraction, maxAttempts=100):
        for attempt in range(maxAttempts):
            floorPosition = np.asarray(self.simulator.pathfinder.get_random_navigable_point(), dtype=float)
            if not np.isfinite(floorPosition).all():
                continue
            anchorPosition = floorPosition + [0, cameraHeight, 0]
            if any(np.linalg.norm(anchorPosition - anchor["position"]) < 1 for anchor in previousAnchors):
                continue
            yaw = float(self.randomGenerator.uniform(-180, 180))
            anchor = {"position": anchorPosition.tolist(), "yawDegrees": yaw, "pitchDegrees": -5.0,
                      "selectionAttempt": attempt + 1, "selectionBaselineMeters": maximumBaseline}
            poses = Geometry.buildCameraPoses(anchorPosition, yaw, -5, maximumBaseline, yawSweepDegrees)
            floorPath = poses[:, :3, 3] - [0, cameraHeight, 0]
            if not all(self.simulator.pathfinder.is_navigable(point) for point in floorPath):
                continue
            captures = [self.captureCameraPose(pose) for pose in poses]
            acceptable = True
            for rgb, depth, _ in captures:
                validDepth = depth[depth > 0]
                if (len(validDepth) < 0.95 * depth.size or np.percentile(validDepth, 5) < 0.35
                        or np.std(rgb.astype(float)) < 15
                        or np.percentile(validDepth, 90) - np.percentile(validDepth, 10) < 0.5):
                    acceptable = False
                    break
            if not acceptable:
                continue
            referenceDepth, referencePose = captures[0][1], captures[0][2] @ Geometry.habitatFromCv
            for _, depth, pose in captures[1:]:
                _, metrics = Geometry.measureReferenceVisibility(
                    referenceDepth, depth, self.intrinsics, referencePose,
                    pose @ Geometry.habitatFromCv, visibilityStride)
                if metrics["referenceVisibleFraction"] < minimumVisibleFraction:
                    acceptable = False
                    break
            if acceptable:
                return anchor, captures
        raise RuntimeError(f"Could not find an anchor after {maxAttempts} attempts in {self.sceneName}. "
                           "Reduce the largest baseline or relax anchor selection settings.")

    @staticmethod
    def createContactSheet(captures, baselineMeters, outputPath):
        thumbnailWidth, thumbnailHeight = 200, 152
        sheet = Image.new("RGB", (thumbnailWidth * 5, (thumbnailHeight + 24) * 2), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (rgb, _, _) in enumerate(captures):
            image = Image.fromarray(rgb)
            image.thumbnail((thumbnailWidth, thumbnailHeight))
            left, top = (index % 5) * thumbnailWidth, (index // 5) * (thumbnailHeight + 24)
            sheet.paste(image, (left, top))
            draw.text((left + 4, top + thumbnailHeight + 3), f"{index:02d} | {baselineMeters:g} m", fill="black")
        sheet.save(outputPath)

    def renderAnchorSweep(self, anchor, largestCaptures, baselineLevels, yawSweepDegrees,
                          outputDir, visibilityStride, minimumVisibleFraction):
        outputDir.mkdir(parents=True)
        referenceRgb, referenceDepth, referencePose = largestCaptures[0]
        referencePoseCv = referencePose @ Geometry.habitatFromCv
        referenceDir = outputDir / "single_image_reference"
        referenceDir.mkdir()
        Image.fromarray(referenceRgb).save(referenceDir / "rgb.png")
        np.save(referenceDir / "depth.npy", referenceDepth)
        np.savez(referenceDir / "camera.npz", intrinsics=self.intrinsics,
                 camera_to_world_cv=referencePoseCv, world_to_camera_cv=np.linalg.inv(referencePoseCv))
        commonMask = referenceDepth[::visibilityStride, ::visibilityStride] > 0
        summaryRows, conditionRecords = [], []
        for baseline in baselineLevels:
            conditionName = f"baseline_{round(baseline * 1000):04d}mm"
            conditionDir = outputDir / conditionName
            (conditionDir / "rgb").mkdir(parents=True)
            (conditionDir / "depth").mkdir()
            poses = Geometry.buildCameraPoses(anchor["position"], anchor["yawDegrees"],
                                              anchor["pitchDegrees"], baseline, yawSweepDegrees)
            captures = largestCaptures if baseline == max(baselineLevels) else [
                (referenceRgb, referenceDepth, referencePose) if index == 0 else self.captureCameraPose(pose)
                for index, pose in enumerate(poses)]
            actualPoses = np.array([capture[2] for capture in captures])
            cameraPosesCv = actualPoses @ Geometry.habitatFromCv
            np.savez(conditionDir / "cameras.npz", intrinsics=self.intrinsics,
                     camera_to_world_cv=cameraPosesCv, world_to_camera_cv=np.linalg.inv(cameraPosesCv),
                     camera_to_world_habitat=actualPoses)
            frameRecords, referenceMasks = [], []
            for index, (rgb, depth, pose) in enumerate(captures):
                validDepth = depth[depth > 0]
                if len(validDepth) < 0.95 * depth.size or np.percentile(validDepth, 5) < 0.35:
                    raise RuntimeError("An intermediate-baseline camera is too close to geometry or sees invalid depth.")
                rgbPath, depthPath = f"rgb/{index:02d}.png", f"depth/{index:02d}.npy"
                Image.fromarray(rgb).save(conditionDir / rgbPath)
                np.save(conditionDir / depthPath, depth)
                visibleMask, metrics = Geometry.measureReferenceVisibility(
                    referenceDepth, depth, self.intrinsics, referencePoseCv, cameraPosesCv[index], visibilityStride)
                if metrics["referenceVisibleFraction"] < minimumVisibleFraction:
                    raise RuntimeError(f"Insufficient common visibility in {conditionDir.name}/{index:02d}.")
                referenceMasks.append(visibleMask)
                commonMask &= visibleMask
                frameRecords.append({"index": index, "rgb": rgbPath, "depth": depthPath, **metrics})
                summaryRows.append({"scene": self.sceneName, "anchor": outputDir.name,
                                    "baselineMeters": baseline, "frameIndex": index, **metrics})
            np.save(conditionDir / "reference_visibility_masks.npy", np.asarray(referenceMasks))
            maxPairBaseline = float(np.linalg.norm(actualPoses[:, None, :3, 3] - actualPoses[None, :, :3, 3], axis=-1).max())
            if not np.isclose(maxPairBaseline, baseline, atol=2e-6):
                raise RuntimeError("Actual camera baseline differs from requested baseline.")
            metadata = {
                "schemaVersion": 1, "scene": self.sceneName, "anchor": anchor,
                "imageCount": 10, "baselineMeters": baseline, "actualMaxPairBaselineMeters": maxPairBaseline,
                "yawSweepDegrees": yawSweepDegrees, "width": self.width, "height": self.height,
                "intrinsics": self.intrinsics.tolist(), "frames": frameRecords,
                "habitatProjectionMatrix": self.projectionMatrix.tolist(),
                "cameras": "cameras.npz", "depthConvention": "float32 optical-axis Z depth in meters; 0 invalid",
                "cameraConvention": "camera_to_world_cv: +X right, +Y down, +Z forward; world +Y up",
                "visibility": {"pixelStride": visibilityStride, "gridOriginPixels": [0, 0],
                               "absoluteDepthToleranceMeters": 0.03, "relativeDepthTolerance": 0.01,
                               "definition": "Reference depth samples reprojected inside target and passing target-depth consistency; nearest pixel."},
            }
            (conditionDir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
            self.createContactSheet(captures, baseline, conditionDir / "contact_sheet.jpg")
            conditionRecords.append({"path": conditionName, "baselineMeters": baseline})
            print(f"  {self.sceneName}/{outputDir.name}/{conditionName}: 10 frames", flush=True)
        validReferenceCount = int((referenceDepth[::visibilityStride, ::visibilityStride] > 0).sum())
        commonFraction = float(commonMask.sum() / validReferenceCount)
        if commonFraction < 0.35:
            raise RuntimeError(f"Only {commonFraction:.1%} of reference samples are shared by all conditions.")
        np.save(outputDir / "shared_reference_mask.npy", commonMask)
        referenceWorldPoints, _ = Geometry.unprojectDepth(referenceDepth, self.intrinsics, referencePoseCv, visibilityStride)
        np.save(outputDir / "shared_world_points.npy", referenceWorldPoints[commonMask.ravel()])
        anchorRecord = {"anchor": anchor, "conditions": conditionRecords,
                        "sharedReferenceFraction": commonFraction, "visibilityPixelStride": visibilityStride,
                        "sharedReferenceSampleCount": int(commonMask.sum()),
                        "sharedMask": "shared_reference_mask.npy", "sharedPoints": "shared_world_points.npy"}
        (outputDir / "anchor_manifest.json").write_text(json.dumps(anchorRecord, indent=2) + "\n")
        return summaryRows, anchorRecord

    @classmethod
    def generateExperiment(cls, datasetDir, outputDir, sceneNames, baselineLevels, anchorsPerScene=2,
                           width=518, height=392, horizontalFovDegrees=70, cameraHeight=1.5,
                           yawSweepDegrees=10, seed=567, visibilityStride=4, minimumVisibleFraction=0.65):
        datasetDir, outputDir = Path(datasetDir), Path(outputDir)
        if outputDir.exists():
            raise FileExistsError(f"Choose a fresh OUTPUT_DIR; preserving {outputDir}")
        if (not baselineLevels or len(set(baselineLevels)) != len(baselineLevels)
                or not np.isfinite(baselineLevels).all() or min(baselineLevels) != 0
                or any(value < 0 or abs(value * 1000 - round(value * 1000)) > 1e-6 for value in baselineLevels)):
            raise ValueError("Provide distinct nonnegative millimeter baselines, including zero.")
        if (anchorsPerScene < 1 or visibilityStride < 1 or cameraHeight <= 0
                or not 0 < minimumVisibleFraction <= 1 or not sceneNames or len(set(sceneNames)) != len(sceneNames)):
            raise ValueError("Invalid anchor, visibility, or scene settings.")
        downloadManifest = json.loads((datasetDir / "download_manifest.json").read_text())
        if set(sceneNames) - set(downloadManifest["selectedScenes"]):
            raise ValueError("Run the downloader for all requested scenes first.")
        outputDir.parent.mkdir(parents=True, exist_ok=True)
        stagingDir = Path(tempfile.mkdtemp(prefix=f".{outputDir.name}.", dir=outputDir.parent))
        try:
            allSummaryRows, sceneRecords = [], []
            for sceneIndex, sceneName in enumerate(sceneNames):
                renderer = cls(datasetDir, sceneName, width, height, horizontalFovDegrees, seed + sceneIndex)
                try:
                    anchors, anchorRecords = [], []
                    for anchorIndex in range(anchorsPerScene):
                        anchor, captures = renderer.chooseAnchor(max(baselineLevels), cameraHeight, yawSweepDegrees,
                                                                anchors, visibilityStride, minimumVisibleFraction)
                        rows, record = renderer.renderAnchorSweep(
                            anchor, captures, baselineLevels, yawSweepDegrees,
                            stagingDir / sceneName / f"anchor_{anchorIndex:02d}", visibilityStride, minimumVisibleFraction)
                        anchors.append(anchor)
                        anchorRecords.append(record)
                        allSummaryRows.extend(rows)
                    sceneRecords.append({"scene": sceneName, "anchors": anchorRecords})
                finally:
                    renderer.close()
            with (stagingDir / "parallax_summary.csv").open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(allSummaryRows[0]))
                writer.writeheader()
                writer.writerows(allSummaryRows)
            import habitat_sim
            manifest = {"schemaVersion": 1, "seed": seed, "dataset": downloadManifest,
                        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                                    "habitatSim": habitat_sim.__version__},
                        "width": width, "height": height, "horizontalFovDegrees": horizontalFovDegrees,
                        "baselineLevelsMeters": list(baselineLevels), "yawSweepDegrees": yawSweepDegrees,
                        "anchorsPerScene": anchorsPerScene, "scenes": sceneRecords,
                        "design": "Identical first image and rotations across conditions; linear camera-right translation scaled by baseline.",
                        "physics": "Enabled to load furniture; never stepped.",
                        "anchorSelection": "Seeded navigable locations; max-baseline sweep must pass depth/texture/visibility checks. Selection is conditional on max-baseline feasibility."}
            (stagingDir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            stagingDir.rename(outputDir)
        except BaseException:
            shutil.rmtree(stagingDir)
            raise
        print(f"Experiment complete: {outputDir}", flush=True)
