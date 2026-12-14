"""Adapt ETH3D low-resolution many-view training scenes to schema version 1.

COLMAP/pycolmap supplies the calibrated fisheye projection and pose parser.
The released undistorted PNGs are paired with reference depth remapped from the
original camera using an explicit half-pixel coordinate conversion. Each scene
exports one selected camera as a chronological sequence with scene laser clouds.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import cv2
import numpy as np
import pycolmap

from Helpers.eth3d_scene_point_cloud import Eth3dScenePointCloud


class Eth3dManyViewDatasetConverter:
    """Export every frame of one camera with timestamps and pinhole geometry."""

    def __init__(self, selectedCameraId=4):
        if not isinstance(selectedCameraId, int) or selectedCameraId < 0:
            raise ValueError("selectedCameraId must be a nonnegative physical camera ID.")
        # These conventions are deliberate protocol choices, not inferred from
        # pixel statistics. Changing them requires a new normalized output.
        self.parameters = {"imageVariant": "published_undistorted", "depthInterpolation": "nearest",
                           "pixelCenters": "integer", "invalidDepthValue": 0,
                           "imageChannels": "RGB_with_replicated_source_grayscale",
                           "maxPublishedPoseMatrixDifference": 1e-5,
                           "selectedCameraId": selectedCameraId}

    @staticmethod
    def indexCameraImages(reconstruction, undistorted=False):
        """Use stream name and integer nanoseconds, never unordered image IDs."""
        images = {}
        suffix = "_undistorted" if undistorted else ""
        for image in reconstruction.images.values():
            match = re.fullmatch(rf"images_rig_cam(\d+){suffix}/(\d+)\.png", image.name)
            if not match:
                raise ValueError(f"Unexpected ETH3D rig image name: {image.name}")
            key = (int(match[1]), int(match[2]))
            if key in images:
                raise ValueError(f"Duplicate camera/timestamp: {key}")
            images[key] = image
        if not images:
            raise ValueError("ETH3D calibration has no rig images.")
        return images

    @staticmethod
    def createDepthRectification(originalCamera, undistortedCamera):
        """Map every output pixel center to its original distorted depth pixel.

        COLMAP places centers at (0.5,0.5), our public dataset uses (0,0).
        Query at output array index +0.5 and subtract 0.5 from the projected
        original coordinate before OpenCV remap. Save K with cx,cy reduced by
        0.5 so the scorer's existing OpenCV-to-RoMa shift remains correct.
        Rectification has no camera rotation, so the z depth is unchanged.
        """
        if undistortedCamera.model_name != "PINHOLE":
            raise ValueError("Expected a published PINHOLE undistorted camera.")
        if originalCamera.model_name not in ("THIN_PRISM_FISHEYE", "PINHOLE"):
            raise ValueError(f"Unsupported ETH3D original model: {originalCamera.model_name}")
        pixelY, pixelX = np.mgrid[:undistortedCamera.height, :undistortedCamera.width]
        outputCenters = np.column_stack([pixelX.ravel()+.5, pixelY.ravel()+.5])
        normalizedRays = undistortedCamera.cam_from_img(outputCenters)
        originalCenters = originalCamera.img_from_cam(np.column_stack([normalizedRays, np.ones(len(normalizedRays))]))
        mapX = (originalCenters[:, 0]-.5).reshape(pixelX.shape).astype(np.float32)
        mapY = (originalCenters[:, 1]-.5).reshape(pixelY.shape).astype(np.float32)
        finiteMap = np.isfinite(mapX) & np.isfinite(mapY)
        mapX[~finiteMap], mapY[~finiteMap] = -1, -1
        intrinsicsMatrix = undistortedCamera.calibration_matrix().copy()
        intrinsicsMatrix[0, 2] -= .5
        intrinsicsMatrix[1, 2] -= .5
        return mapX, mapY, intrinsicsMatrix

    @staticmethod
    def readOriginalDepth(depthPath, width, height):
        """ETH3D stores row-major float32 optical z in meters, invalid=infinity.

        Despite the .png suffix, this is not a PNG file. Do not apply TUM's
        1/5000 scale. Byte count checking catches mismatched image variants.
        """
        depthPath = Path(depthPath)
        if depthPath.stat().st_size != width*height*4:
            raise ValueError(f"ETH3D depth byte count disagrees with calibration: {depthPath}")
        depth = np.fromfile(depthPath, dtype="<f4").reshape(height, width)
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        return depth

    def convertScene(self, extractedDirectory, outputDirectory, sceneName, sourceArchiveRecords=None):
        """Atomically create one camera dataset plus independent scene clouds."""
        extractedDirectory, outputDirectory = Path(extractedDirectory).resolve(), Path(outputDirectory).resolve()
        if outputDirectory.exists():
            raise FileExistsError(f"Choose a new scene output folder: {outputDirectory}")
        originalRoot = extractedDirectory / f"{sceneName}_rig" / sceneName
        undistortedRoot = extractedDirectory / f"{sceneName}_rig_undistorted" / sceneName
        originalCalibration = originalRoot / "rig_calibration"
        undistortedCalibration = undistortedRoot / "rig_calibration_undistorted"
        depthRoot = extractedDirectory / f"{sceneName}_rig_depth" / sceneName / "ground_truth_depth"
        cleanAlignment = extractedDirectory / f"{sceneName}_scan_clean" / sceneName / "scan_clean/scan_alignment.mlp"
        evalAlignment = extractedDirectory / f"{sceneName}_rig_scan_eval" / sceneName / "rig_scan_eval/scan_alignment.mlp"
        originalModel = pycolmap.Reconstruction(str(originalCalibration))
        undistortedModel = pycolmap.Reconstruction(str(undistortedCalibration))
        originalImages = self.indexCameraImages(originalModel)
        undistortedImages = self.indexCameraImages(undistortedModel, undistorted=True)
        selectedCameraId = self.parameters["selectedCameraId"]
        availableCameraIds = sorted({key[0] for key in originalImages})
        if selectedCameraId not in availableCameraIds:
            raise ValueError(f"Camera {selectedCameraId} is unavailable; available cameras: {availableCameraIds}")
        # The other rig views stay in Raw. Only the selected physical stream is
        # compared, rectified, and exported; camera/calibration IDs can differ.
        originalImages = {key: image for key, image in originalImages.items() if key[0] == selectedCameraId}
        undistortedImages = {key: image for key, image in undistortedImages.items() if key[0] == selectedCameraId}
        if originalImages.keys() != undistortedImages.keys():
            raise ValueError("Original and undistorted camera/timestamp sets differ.")
        outputDirectory.parent.mkdir(parents=True, exist_ok=True)
        stagingDirectory = Path(tempfile.mkdtemp(prefix=f".{sceneName}_", dir=outputDirectory.parent))
        try:
            (stagingDirectory / "point_cloud").mkdir()
            (stagingDirectory / "source_metadata").mkdir()
            cloudRecords = {}
            for cloudName, alignmentPath, kind in (
                    ("scene_independent_clean", cleanAlignment, "independent_clean_laser_scans"),
                    ("scene_independent_eval", evalAlignment, "independent_rig_evaluation_laser_scans")):
                print(f"{sceneName}: merging {cloudName}", flush=True)
                cloud = Eth3dScenePointCloud.mergeAlignedScans(alignmentPath, stagingDirectory / f"point_cloud/{cloudName}.ply")
                for scan in cloud["sourceScans"]:
                    scan["filePath"] = str(Path(scan["filePath"]).relative_to(extractedDirectory))
                cloud["sourceScanPathsRelativeTo"] = "sourceDirectory"
                cloudRecords[cloudName] = {**cloud, "filePath": f"point_cloud/{cloudName}.ply", "kind": kind}
                shutil.copy2(alignmentPath, stagingDirectory / "source_metadata" / f"{cloudName}_scan_alignment.mlp")
            metadataHashes = {}
            for variant, calibrationDirectory in (("original", originalCalibration), ("undistorted", undistortedCalibration)):
                for fileName in ("cameras.txt", "images.txt"):
                    destination = stagingDirectory / "source_metadata" / f"{variant}_{fileName}"
                    shutil.copy2(calibrationDirectory / fileName, destination)
                    metadataHashes[destination.name] = hashlib.sha256(destination.read_bytes()).hexdigest()
            streamRecords = []
            for physicalCameraId in (selectedCameraId,):
                cameraDirectory = stagingDirectory / f"camera_{physicalCameraId}"
                for folder in ("rgb", "depth", "point_cloud", "source_metadata"):
                    (cameraDirectory / folder).mkdir(parents=True, exist_ok=True)
                # Each camera folder is self-contained. Same-volume hard links
                # share the large clouds; moving/copying one folder still works.
                for cloudName in cloudRecords:
                    os.link(stagingDirectory / f"point_cloud/{cloudName}.ply", cameraDirectory / f"point_cloud/{cloudName}.ply")
                for metadataPath in (stagingDirectory / "source_metadata").iterdir():
                    shutil.copy2(metadataPath, cameraDirectory / "source_metadata" / metadataPath.name)
                timestampKeys = sorted(key for key in originalImages if key[0] == physicalCameraId)
                firstTimestampNs = timestampKeys[0][1]
                rectificationMaps, frameCount, eligibleCount = {}, 0, 0
                with (cameraDirectory / "frames.jsonl").open("w") as frameFile, (cameraDirectory / "frames.csv").open("w", newline="") as tableFile:
                    tableFields = ["frameNumber", "cameraId", "sourceImageId", "timestampNs", "timestampSeconds",
                                   "elapsedSeconds", "rgbFilePath", "depthFilePath", "width", "height",
                                   "intrinsicsMatrix", "cameraToWorldMatrix", "worldToCameraMatrix",
                                   "validDepthFraction", "eligibleForOverlap", "pointCloudFilePath", "evaluationPointCloudFilePath"]
                    tableWriter = csv.DictWriter(tableFile, fieldnames=tableFields, lineterminator="\n")
                    tableWriter.writeheader()
                    for frameNumber, key in enumerate(timestampKeys):
                        originalImage, undistortedImage = originalImages[key], undistortedImages[key]
                        originalCamera = originalModel.cameras[originalImage.camera_id]
                        undistortedCamera = undistortedModel.cameras[undistortedImage.camera_id]
                        calibrationKey = (originalImage.camera_id, undistortedImage.camera_id)
                        if calibrationKey not in rectificationMaps:
                            rectificationMaps[calibrationKey] = self.createDepthRectification(originalCamera, undistortedCamera)
                        mapX, mapY, intrinsicsMatrix = rectificationMaps[calibrationKey]
                        worldToCamera = np.eye(4)
                        worldToCamera[:3] = undistortedImage.cam_from_world().matrix()
                        originalWorldToCamera = np.eye(4)
                        originalWorldToCamera[:3] = originalImage.cam_from_world().matrix()
                        poseMatrixDifference = float(np.max(np.abs(worldToCamera-originalWorldToCamera)))
                        # Text-export rounding differs slightly between archive
                        # variants (observed ~1.5e-7 in Delivery Area). Record
                        # that difference; reject actual pose changes rather
                        # than silently treating rotated cameras as identical.
                        if poseMatrixDifference > self.parameters["maxPublishedPoseMatrixDifference"]:
                            raise ValueError("Published undistortion changed camera pose; depth requires a rotated reprojection.")
                        timestampNs = key[1]
                        rgbFilePath, depthFilePath = f"rgb/{frameNumber:06d}.png", f"depth/{frameNumber:06d}.npy"
                        sourceRgbPath = undistortedRoot / "images" / undistortedImage.name
                        sourceDepthPath = depthRoot / originalImage.name
                        bgrImage = cv2.imread(str(sourceRgbPath), cv2.IMREAD_COLOR)
                        if bgrImage is None or bgrImage.shape[:2] != (undistortedCamera.height, undistortedCamera.width):
                            raise ValueError(f"Unreadable RGB or incorrect dimensions: {sourceRgbPath}")
                        if not cv2.imwrite(str(cameraDirectory / rgbFilePath), bgrImage):
                            raise OSError(f"RGB export failed: {rgbFilePath}")
                        ineligibleReasons = []
                        validDepthFraction = 0.
                        if sourceDepthPath.is_file():
                            originalDepth = self.readOriginalDepth(sourceDepthPath, originalCamera.width, originalCamera.height)
                            depthMeters = cv2.remap(originalDepth, mapX, mapY, cv2.INTER_NEAREST,
                                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                            np.save(cameraDirectory / depthFilePath, depthMeters, allow_pickle=False)
                            validDepthFraction = float(np.count_nonzero(depthMeters > 0) / depthMeters.size)
                            if not validDepthFraction:
                                ineligibleReasons.append("no_valid_depth")
                        else:
                            depthFilePath = None
                            ineligibleReasons.append("missing_source_depth")
                        cameraToWorld = np.linalg.inv(worldToCamera)
                        frameRecord = {
                            "frameNumber": frameNumber, "cameraId": physicalCameraId,
                            "sourceImageId": originalImage.image_id,
                            "sourceColmapCameraId": originalImage.camera_id,
                            "undistortedColmapCameraId": undistortedImage.camera_id,
                            "timestampNs": timestampNs, "timestampSeconds": timestampNs/1_000_000_000,
                            "elapsedSeconds": (timestampNs-firstTimestampNs)/1_000_000_000,
                            "rgbFilePath": rgbFilePath, "depthFilePath": depthFilePath,
                            "width": undistortedCamera.width, "height": undistortedCamera.height,
                            "intrinsicsMatrix": intrinsicsMatrix.tolist(),
                            "cameraToWorldMatrix": cameraToWorld.tolist(), "worldToCameraMatrix": worldToCamera.tolist(),
                            "sourceWorldToCameraMatrix": originalWorldToCamera.tolist(),
                            "publishedPoseMatrixMaxAbsDifference": poseMatrixDifference,
                            "sourceRgbFilePath": undistortedImage.name, "sourceDepthFilePath": originalImage.name,
                            "depthTimestampSeconds": timestampNs/1_000_000_000 if depthFilePath else None,
                            "depthTimeDeltaSeconds": 0. if depthFilePath else None,
                            "poseAssociation": {"status": "provided_per_image", "interpolated": False},
                            "validDepthFraction": validDepthFraction,
                            "eligibleForOverlap": not ineligibleReasons, "ineligibleReasons": ineligibleReasons,
                            "pointCloudFilePath": "point_cloud/scene_independent_clean.ply",
                            "evaluationPointCloudFilePath": "point_cloud/scene_independent_eval.ply"}
                        frameFile.write(json.dumps(frameRecord, allow_nan=False) + "\n")
                        tableWriter.writerow({field: json.dumps(frameRecord[field], separators=(",", ":"))
                                              if isinstance(frameRecord[field], (list, dict)) else frameRecord[field]
                                              for field in tableFields})
                        frameCount += 1
                        eligibleCount += int(not ineligibleReasons)
                datasetName = f"ETH3D_{sceneName}_camera_{physicalCameraId}"
                datasetManifest = {
                    "schemaVersion": 1, "datasetName": datasetName, "sceneName": sceneName, "cameraId": physicalCameraId,
                    "framesFilePath": "frames.jsonl", "framesTableFilePath": "frames.csv",
                    "frameCount": frameCount, "eligibleFrameCount": eligibleCount,
                    "sourceDocumentation": "https://www.eth3d.net/documentation",
                    "sourceDirectory": os.path.relpath(extractedDirectory, outputDirectory / f"camera_{physicalCameraId}"), "sourceMetadataSha256": metadataHashes,
                    "conversionParameters": self.parameters, "software": {"pycolmap": pycolmap.__version__, "opencv": cv2.__version__},
                    "sourceArchives": sourceArchiveRecords or {},
                    "cameraAxes": "OpenCV: x right, y down, z forward", "pixelCenters": "integer",
                    "depthUnits": "meters", "depthMeaning": "optical_axis_z", "invalidDepthValue": 0,
                    "worldCoordinateFrame": "eth3d_scene_world", "extrinsicsType": "rigid",
                    "timestampNote": "timestampNs is exact; timestampSeconds is a floating-point convenience; elapsedSeconds uses integer differences.",
                    "rectification": {"applied": True, "rgb": "published undistorted PNG, grayscale replicated to RGB",
                                      "depth": "pycolmap output rays projected to original camera; nearest sample; zero outside",
                                      "principalPointShiftFromColmapPixels": [-.5, -.5], "outputDistortionCoefficients": []},
                    "pointCloud": cloudRecords["scene_independent_clean"],
                    "independentPointCloud": cloudRecords["scene_independent_clean"],
                    "evaluationPointCloud": cloudRecords["scene_independent_eval"]}
                (cameraDirectory / "dataset.json").write_text(json.dumps(datasetManifest, indent=2, allow_nan=False) + "\n")
                streamRecords.append({"cameraId": physicalCameraId, "datasetDirectory": f"camera_{physicalCameraId}",
                                      "frameCount": frameCount, "eligibleFrameCount": eligibleCount})
                print(f"{datasetName}: {frameCount} frames, {eligibleCount} eligible", flush=True)
            sceneManifest = {"sceneName": sceneName, "conversionParameters": self.parameters,
                             "sourceDirectory": os.path.relpath(extractedDirectory, outputDirectory),
                             "sourceArchives": sourceArchiveRecords or {}, "streams": streamRecords,
                             "pointCloud": cloudRecords["scene_independent_clean"],
                             "evaluationPointCloud": cloudRecords["scene_independent_eval"]}
            (stagingDirectory / "scene.json").write_text(json.dumps(sceneManifest, indent=2) + "\n")
            if outputDirectory.exists():
                raise FileExistsError(outputDirectory)
            stagingDirectory.rename(outputDirectory)
        except BaseException:
            shutil.rmtree(stagingDirectory)
            raise
        print(f"Scene written: {outputDirectory}", flush=True)
        return sceneManifest
