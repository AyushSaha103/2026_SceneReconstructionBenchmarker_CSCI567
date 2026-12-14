"""Small normalized ETH3D-shaped fixtures without native COLMAP imports."""

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from Helpers.rgbd_frame_dataset import RgbdFrameDataset


class PointCloudFixture:
    @staticmethod
    def createDataset(root):
        root = Path(root)
        directory = root / "normalized/delivery_area/camera_4"
        for name in ("rgb", "depth", "point_cloud"):
            (directory / name).mkdir(parents=True, exist_ok=True)
        xyz = [(0, 0, 2), (1, 0, 2), (-1, 0, 2), (0, 0, 4), (20, 0, 2), (0, 0, -2), (0, 1, 2)]
        points = np.array([(*point, index*10, 100, 200) for index, point in enumerate(xyz)],
                          dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                 ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        cloudPath = directory / "point_cloud/reference.ply"
        PlyData([PlyElement.describe(points, "vertex")], text=False, byte_order="<").write(cloudPath)
        frames = []
        for number in range(2):
            depth = np.full((5, 7), 2., dtype=np.float32)
            if number == 0:
                depth[3, 3] = 0
            np.save(directory / f"depth/{number:06d}.npy", depth)
            cv2.imwrite(str(directory / f"rgb/{number:06d}.png"), np.full((5, 7, 3), 120, np.uint8))
            pose = np.eye(4)
            pose[0, 3] = number
            frames.append({"frameNumber": number, "cameraId": 4, "timestampNs": 1000000000+number*100000000,
                           "timestampSeconds": 1.+number*.1, "width": 7, "height": 5,
                           "rgbFilePath": f"rgb/{number:06d}.png", "depthFilePath": f"depth/{number:06d}.npy",
                           "intrinsicsMatrix": [[2., 0, 3.], [0, 2., 2.], [0, 0, 1.]],
                           "cameraToWorldMatrix": pose.tolist(), "worldToCameraMatrix": np.linalg.inv(pose).tolist(),
                           "eligibleForOverlap": True, "ineligibleReasons": []})
        (directory / "frames.jsonl").write_text("".join(json.dumps(frame)+"\n" for frame in frames))
        cloud = {"filePath": "point_cloud/reference.ply", "pointCount": len(points),
                 "coordinateFrame": "eth3d_scene_world", "independentGroundTruth": True}
        manifest = {"schemaVersion": 1, "datasetName": "ETH3D_fixture_camera_4", "sceneName": "delivery_area", "cameraId": 4,
                    "framesFilePath": "frames.jsonl", "frameCount": 2, "eligibleFrameCount": 2,
                    "depthUnits": "meters", "depthMeaning": "optical_axis_z", "pixelCenters": "integer",
                    "worldCoordinateFrame": "eth3d_scene_world", "evaluationPointCloud": cloud, "pointCloud": cloud}
        (directory / "dataset.json").write_text(json.dumps(manifest))
        scene = {"streams": [{"cameraId": 4, "datasetDirectory": "camera_4"}]}
        (directory.parent / "scene.json").write_text(json.dumps(scene))
        (root / "normalized/catalog.json").write_text(json.dumps({"scenes": [{"sceneName": "delivery_area"}]}))
        return RgbdFrameDataset(directory)

    @staticmethod
    def createSelection(dataset, directory, numbers=(0, 1)):
        directory = Path(directory).resolve()
        directory.mkdir(parents=True)
        manifest = {"sourceDatasetDirectory": os.path.relpath(dataset.datasetDirectory, directory),
                    "sourceDatasetManifestSha256": hashlib.sha256((dataset.datasetDirectory / "dataset.json").read_bytes()).hexdigest(),
                    "sourceFrameIndexSha256": hashlib.sha256((dataset.datasetDirectory / "frames.jsonl").read_bytes()).hexdigest(),
                    "selectedFrames": [{"frameRecord": dataset.frames[number]} for number in numbers]}
        path = directory / "selected_frames.json"
        path.write_text(json.dumps(manifest))
        return path
