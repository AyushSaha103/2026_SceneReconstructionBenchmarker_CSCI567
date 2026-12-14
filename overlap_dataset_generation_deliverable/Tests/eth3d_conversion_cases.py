"""Small real COLMAP/PLY fixtures check the ETH3D adapter's geometry contract."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
import pycolmap

from Helpers.eth3d_many_view_dataset_converter import Eth3dManyViewDatasetConverter
from Helpers.eth3d_scene_point_cloud import Eth3dScenePointCloud
from Helpers.rgbd_frame_dataset import RgbdFrameDataset


class Eth3dDatasetConversionTests(unittest.TestCase):
    def setUp(self):
        self.temporaryDirectory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporaryDirectory.name)
        self.extracted = self.root / "Extracted"
        self.sceneName = "fixture"
        self.timestamps = [1_500_000_000_000_000_123, 1_500_000_000_073_728_123]
        self.converter = Eth3dManyViewDatasetConverter()

    def tearDown(self):
        self.temporaryDirectory.cleanup()

    def createSceneFixture(self):
        for undistorted in (False, True):
            archiveSuffix = "_rig_undistorted" if undistorted else "_rig"
            calibrationName = "rig_calibration_undistorted" if undistorted else "rig_calibration"
            variantRoot = self.extracted / (self.sceneName + archiveSuffix) / self.sceneName
            calibrationRoot = variantRoot / calibrationName
            calibrationRoot.mkdir(parents=True)
            cameraRows, imageRows = [], []
            for cameraNumber in range(4):
                cameraId = cameraNumber + (21 if undistorted else 11)
                cameraRows.append(f"{cameraId} PINHOLE 8 6 5 5 4 3")
                streamName = f"images_rig_cam{cameraNumber+4}" + ("_undistorted" if undistorted else "")
                (variantRoot / "images" / streamName).mkdir(parents=True)
                for timeIndex, timestamp in enumerate(self.timestamps):
                    imageId = 100 - cameraNumber*10 - timeIndex  # deliberately reverse time order
                    imageName = f"{streamName}/{timestamp}.png"
                    imageRows.extend([f"{imageId} 1 0 0 0 {timeIndex*.1} 0 0 {cameraId} {imageName}", ""])
                    cv2.imwrite(str(variantRoot / "images" / imageName), np.arange(48, dtype=np.uint8).reshape(6, 8))
                    if not undistorted:
                        depthPath = self.extracted / f"{self.sceneName}_rig_depth" / self.sceneName / "ground_truth_depth" / imageName
                        depthPath.parent.mkdir(parents=True, exist_ok=True)
                        depth = np.full((6, 8), 2., dtype="<f4")
                        depth[0, 0] = np.inf
                        depth.tofile(depthPath)
            (calibrationRoot / "cameras.txt").write_text("\n".join(cameraRows) + "\n")
            (calibrationRoot / "images.txt").write_text("\n".join(imageRows) + "\n")
            (calibrationRoot / "points3D.txt").write_text("# No sparse points needed\n")
        for archiveSuffix, folder in (("_scan_clean", "scan_clean"), ("_rig_scan_eval", "rig_scan_eval")):
            cloudRoot = self.extracted / (self.sceneName + archiveSuffix) / self.sceneName / folder
            cloudRoot.mkdir(parents=True)
            points = np.array([(1., 2., 3., 11, 22, 33), (4., 5., 6., 44, 55, 66)],
                              dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
            PlyData([PlyElement.describe(points, "vertex")], text=False, byte_order="<").write(cloudRoot / "scan1.ply")
            (cloudRoot / "scan_alignment.mlp").write_text(
                '<MeshLabProject><MeshGroup><MLMesh filename="scan1.ply"><MLMatrix44>'
                '1 0 0 5\n0 1 0 0\n0 0 1 0\n0 0 0 1'
                '</MLMatrix44></MLMesh></MeshGroup></MeshLabProject>')

    def testIdentityRectificationPreservesPixelCentersAndKnownDepth(self):
        camera = pycolmap.Camera(model="PINHOLE", width=8, height=6, params=[5., 5., 4., 3.])
        mapX, mapY, intrinsics = self.converter.createDepthRectification(camera, camera)
        pixelY, pixelX = np.mgrid[:6, :8]
        np.testing.assert_allclose(mapX, pixelX, atol=1e-6)
        np.testing.assert_allclose(mapY, pixelY, atol=1e-6)
        np.testing.assert_allclose(intrinsics, [[5, 0, 3.5], [0, 5, 2.5], [0, 0, 1]])

    def testFisheyeRemappingUsesCalibratedProjectionAndPreservesPlanarZ(self):
        original = pycolmap.Camera(model="THIN_PRISM_FISHEYE", width=16, height=12,
                                  params=[10., 10., 8., 6., .01, -.01, 0., 0., 0., 0., 0., 0.])
        output = pycolmap.Camera(model="PINHOLE", width=16, height=12, params=[10., 10., 8., 6.])
        mapX, mapY, _ = self.converter.createDepthRectification(original, output)
        pointRay = np.array([(3.5-8)/10, (4.5-6)/10, 1.])
        expected = original.img_from_cam(pointRay) - .5
        np.testing.assert_allclose([mapX[4, 3], mapY[4, 3]], expected, atol=1e-6)
        depth = cv2.remap(np.full((12, 16), 2., np.float32), mapX, mapY, cv2.INTER_NEAREST)
        self.assertTrue(np.all(depth[depth > 0] == 2.))

    def testRawFloatDepthIsMetersAndMissingBecomesZero(self):
        path = self.root / "not_really_a_png.png"
        np.array([[2., np.inf], [np.nan, -1.]], dtype="<f4").tofile(path)
        np.testing.assert_array_equal(self.converter.readOriginalDepth(path, 2, 2), [[2, 0], [0, 0]])
        with self.assertRaises(ValueError):
            self.converter.readOriginalDepth(path, 3, 2)

    def testCompleteSceneExportsOnlyDefaultCameraAndWorldCloud(self):
        self.createSceneFixture()
        scene = self.converter.convertScene(self.extracted, self.root / "normalized", self.sceneName)
        self.assertEqual([stream["cameraId"] for stream in scene["streams"]], [4])
        self.assertEqual(sorted(path.name for path in (self.root / "normalized").glob("camera_*")), ["camera_4"])
        for cameraId in (4,):
            dataset = RgbdFrameDataset(self.root / f"normalized/camera_{cameraId}")
            self.assertEqual([frame["timestampNs"] for frame in dataset.frames], self.timestamps)
            self.assertGreater(dataset.frames[0]["sourceImageId"], dataset.frames[1]["sourceImageId"])
            self.assertAlmostEqual(dataset.frames[1]["elapsedSeconds"], .073728)
            self.assertEqual(dataset.manifest["eligibleFrameCount"], 2)
            depth = np.load(dataset.resolveDatasetPath(dataset.frames[0]["depthFilePath"]))
            self.assertEqual(depth[0, 0], 0.)
            self.assertEqual(depth[1, 1], 2.)
            np.testing.assert_allclose(dataset.frames[1]["cameraToWorldMatrix"][0][3], -.1)
            image = cv2.imread(str(dataset.resolveDatasetPath(dataset.frames[0]["rgbFilePath"])), cv2.IMREAD_UNCHANGED)
            self.assertEqual(image.shape, (6, 8, 3))
            np.testing.assert_array_equal(image[..., 0], image[..., 2])
            cloud = PlyData.read(dataset.resolveDatasetPath(dataset.manifest["pointCloud"]["filePath"]))
            np.testing.assert_allclose(cloud["vertex"]["x"], [6., 9.])
            np.testing.assert_array_equal(cloud["vertex"]["red"], [11, 44])
            self.assertTrue(dataset.manifest["pointCloud"]["independentGroundTruth"])
            self.assertTrue((dataset.datasetDirectory / "frames.csv").is_file())
        with self.assertRaises(FileExistsError):
            self.converter.convertScene(self.extracted, self.root / "normalized", self.sceneName)

    def testMissingDepthRetainsTheImageRecord(self):
        self.createSceneFixture()
        depthPath = self.extracted / f"{self.sceneName}_rig_depth" / self.sceneName / f"ground_truth_depth/images_rig_cam4/{self.timestamps[0]}.png"
        depthPath.unlink()
        self.converter.convertScene(self.extracted, self.root / "normalized", self.sceneName)
        dataset = RgbdFrameDataset(self.root / "normalized/camera_4")
        self.assertEqual(len(dataset.frames), 2)
        self.assertIsNone(dataset.frames[0]["depthFilePath"])
        self.assertFalse(dataset.frames[0]["eligibleForOverlap"])
        self.assertEqual(dataset.frames[0]["ineligibleReasons"], ["missing_source_depth"])

    def testConfiguredPhysicalCameraIsTheOnlyExportedStream(self):
        self.createSceneFixture()
        converter = Eth3dManyViewDatasetConverter(selectedCameraId=6)
        scene = converter.convertScene(self.extracted, self.root / "normalized", self.sceneName)
        self.assertEqual([stream["cameraId"] for stream in scene["streams"]], [6])
        self.assertEqual(sorted(path.name for path in (self.root / "normalized").glob("camera_*")), ["camera_6"])
        dataset = RgbdFrameDataset(self.root / "normalized/camera_6")
        self.assertTrue(all(frame["cameraId"] == 6 for frame in dataset.frames))
        self.assertTrue(all(frame["sourceColmapCameraId"] == 13 for frame in dataset.frames))

    def testUnavailableCameraFailsBeforeCreatingOutput(self):
        self.createSceneFixture()
        converter = Eth3dManyViewDatasetConverter(selectedCameraId=99)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            converter.convertScene(self.extracted, self.root / "normalized", self.sceneName)
        self.assertFalse((self.root / "normalized").exists())

    def testMalformedScanAlignmentFailsClearly(self):
        path = self.root / "bad.mlp"
        path.write_text('<MeshLabProject><MLMesh filename="missing.ply"><MLMatrix44>1 2</MLMatrix44></MLMesh></MeshLabProject>')
        with self.assertRaises(ValueError):
            Eth3dScenePointCloud.readScanTransforms(path)

    def testPublishedPoseRoundingAllowedButActualChangesRejected(self):
        self.createSceneFixture()
        imagePath = self.extracted / f"{self.sceneName}_rig_undistorted" / self.sceneName / "rig_calibration_undistorted/images.txt"
        lines = imagePath.read_text().splitlines()
        firstRow = lines[0].split()
        firstRow[5] = "0.000005"
        lines[0] = " ".join(firstRow)
        imagePath.write_text("\n".join(lines) + "\n")
        self.converter.convertScene(self.extracted, self.root / "rounded", self.sceneName)
        dataset = RgbdFrameDataset(self.root / "rounded/camera_4")
        self.assertAlmostEqual(dataset.frames[0]["publishedPoseMatrixMaxAbsDifference"], .000005)
        firstRow[5] = "0.1"
        lines[0] = " ".join(firstRow)
        imagePath.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "changed camera pose"):
            self.converter.convertScene(self.extracted, self.root / "changed", self.sceneName)
        self.assertFalse((self.root / "changed").exists())


if __name__ == "__main__":
    unittest.main()
