"""Live 3D Depth Reconstruction (`yolo26n-depth` + Point Cloud Trajectory Viewer + Comparison Viewer)."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time
from typing import Optional

import cv2
import numpy as np
import open3d as o3d
from ultralytics import YOLO

from Helpers.concatenated_video_frame_viewer import ConcatenatedVideoFrameViewer
from Helpers.point_cloud_and_camera_trajectory_viewer import PointCloudAndCameraTrajectoryViewer
from Helpers.yolo_depth_point_cloud_reconstructor import YoloDepthPointCloudReconstructor

# --- Global Configuration Parameters (No CLI Args) ---
BASE_DIR = Path(__file__).resolve().parent
INPUT_MODE = "mp4"  # "mp4" (every frame sequentially) or "webcam" (live latest frame)

WEBCAM_INDEX, CAP_WIDTH, CAP_HEIGHT = 0, 640, 480
WEBCAM_INTRINSICS_PATH = str(BASE_DIR / "Inputs" / "Webcam" / "camera_intrinsics.json")

SCENE_DIR = BASE_DIR / "Inputs" / "GooglePixelVideos" / "9648"
MP4_VIDEO_PATH = str(SCENE_DIR / "9648.mp4")
MP4_INTRINSICS_PATH = str(SCENE_DIR / "camera_intrinsics.json")
MP4_LOOP = False

DEPTH_MODEL_PATH = str(BASE_DIR / "Models" / "yolo26n-depth.pt")
DEPTH_IMGSZ, POINT_STRIDE = 512, 3
ORIGIN_EXTRINSIC = np.eye(4, dtype=np.float64)


def openConfiguredVideoCaptureSource() -> tuple[str, cv2.VideoCapture, str, str]:
    """Open either the configured webcam or MP4 scene capture and return source metadata."""
    inputMode = INPUT_MODE.strip().lower()
    if inputMode not in ("webcam", "mp4"):
        raise ValueError(f"INPUT_MODE must be 'mp4' or 'webcam', got {INPUT_MODE!r}")
    captureSource = WEBCAM_INDEX if inputMode == "webcam" else MP4_VIDEO_PATH
    intrinsicsFilePath = WEBCAM_INTRINSICS_PATH if inputMode == "webcam" else MP4_INTRINSICS_PATH
    if inputMode == "mp4" and not (Path(MP4_VIDEO_PATH).exists() and Path(MP4_INTRINSICS_PATH).exists()):
        raise FileNotFoundError(f"Missing MP4 or intrinsics in {SCENE_DIR}")
    videoCapture = cv2.VideoCapture(captureSource)
    if not videoCapture.isOpened():
        raise RuntimeError(f"Could not open video source: {captureSource}")
    if inputMode == "webcam":
        videoCapture.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
        videoCapture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
        videoCapture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    sourceDescription = f"webcam {WEBCAM_INDEX}" if inputMode == "webcam" else Path(MP4_VIDEO_PATH).name
    return inputMode, videoCapture, intrinsicsFilePath, sourceDescription


def runYoloDepthPointCloudReconstruction() -> None:
    """Run live 3D depth reconstruction with frozen origin extrinsics and comparison viewer."""
    # 1. Load capture source, YOLO depth model, intrinsics, and GUI viewers once on startup.
    assert ORIGIN_EXTRINSIC.shape == (4, 4) and np.allclose(ORIGIN_EXTRINSIC, np.eye(4))
    inputMode, videoCapture, intrinsicsFilePath, sourceDescription = openConfiguredVideoCaptureSource()
    print(f"Loading {Path(DEPTH_MODEL_PATH).name} and streaming {sourceDescription}...")
    depthModel = YOLO(DEPTH_MODEL_PATH)
    cameraIntrinsics = json.loads(Path(intrinsicsFilePath).read_text(encoding="utf-8"))["full_resolution"]

    trajectoryViewer = PointCloudAndCameraTrajectoryViewer()
    comparisonViewer = ConcatenatedVideoFrameViewer("Live Video | YOLO Depth", (1120, 360))
    stopEvent = threading.Event()
    # 1-slot handoff queue: keeps Open3D/OpenCV UI updates on the main thread while YOLO runs off-thread.
    reconstructedFrameQueue: queue.Queue[tuple[np.ndarray, np.ndarray, o3d.geometry.PointCloud]] = queue.Queue(maxsize=1)
    latestWebcamBgrFrame: Optional[np.ndarray] = None

    # 2. Background workers: continuously drain webcam frames (if live) and run YOLO inference.
    def captureLatestWebcamFrames() -> None:
        # Drain the camera driver continuously so slow depth inference never reads stale buffered frames.
        nonlocal latestWebcamBgrFrame
        while not stopEvent.is_set():
            frameReadOk, bgrFrame = videoCapture.read()
            if frameReadOk and bgrFrame is not None:
                latestWebcamBgrFrame = bgrFrame
            else:
                time.sleep(0.01)

    def inferDepthAndProjectPointClouds() -> None:
        lastInferredBgrFrame = None
        while not stopEvent.is_set():
            if inputMode == "mp4":
                frameReadOk, bgrFrame = videoCapture.read()
                if not frameReadOk or bgrFrame is None:
                    if MP4_LOOP:
                        videoCapture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break
            else:
                bgrFrame = latestWebcamBgrFrame
                if bgrFrame is None or bgrFrame is lastInferredBgrFrame:
                    time.sleep(0.005)
                    continue
                lastInferredBgrFrame = bgrFrame

            rgbFrame = cv2.cvtColor(bgrFrame, cv2.COLOR_BGR2RGB)
            depthMap = YoloDepthPointCloudReconstructor.inferYoloDepthMapFromRgbFrame(rgbFrame, depthModel, DEPTH_IMGSZ)
            pointCloud = YoloDepthPointCloudReconstructor.projectRgbdFrameToPointCloud(rgbFrame, depthMap, cameraIntrinsics, POINT_STRIDE)
            reconstructedFrameBundle = (bgrFrame, depthMap, pointCloud)

            # In webcam mode drop any unread older result; in MP4 mode wait so every frame is rendered.
            while not stopEvent.is_set():
                try:
                    if inputMode == "webcam":
                        with reconstructedFrameQueue.mutex:
                            reconstructedFrameQueue.queue.clear()
                    reconstructedFrameQueue.put(reconstructedFrameBundle, timeout=0.05)
                    break
                except queue.Full:
                    continue

    backgroundWorkerThreads = [threading.Thread(target=inferDepthAndProjectPointClouds, daemon=True)]
    if inputMode == "webcam":
        backgroundWorkerThreads.append(threading.Thread(target=captureLatestWebcamFrames, daemon=True))
    for workerThread in backgroundWorkerThreads:
        workerThread.start()

    # 3. Main-thread render loop: update Open3D + 2D comparison window and keep UI controls responsive.
    latestDepthHeatmapBgr, lastDisplayedWebcamBgrFrame = None, None
    try:
        while trajectoryViewer.isWindowOpen:
            displayInputBgrFrame = None
            try:
                bgrFrame, depthMap, pointCloud = reconstructedFrameQueue.get_nowait()
                latestDepthHeatmapBgr = YoloDepthPointCloudReconstructor.colorizeDepthMapToBgrHeatmap(depthMap)
                assert np.allclose(ORIGIN_EXTRINSIC, np.eye(4))
                if not trajectoryViewer.updatePointCloudAndCameraPose(pointCloud, ORIGIN_EXTRINSIC):
                    break
                if inputMode == "mp4":
                    displayInputBgrFrame = bgrFrame
            except queue.Empty:
                # Keep Open3D orbit/pan/zoom smooth while the next frame is still being inferred.
                if not trajectoryViewer.pollViewerWindowEvents():
                    break

            # In webcam mode show the newest raw camera frame immediately alongside the latest depth map.
            if inputMode == "webcam" and latestWebcamBgrFrame is not None and latestWebcamBgrFrame is not lastDisplayedWebcamBgrFrame:
                displayInputBgrFrame = lastDisplayedWebcamBgrFrame = latestWebcamBgrFrame
            if displayInputBgrFrame is not None:
                comparisonViewer.displayConcatenatedFrames({
                    "Input": displayInputBgrFrame,
                    "YOLO Depth Nano": latestDepthHeatmapBgr if latestDepthHeatmapBgr is not None else np.zeros_like(displayInputBgrFrame),
                })

            if comparisonViewer.isWindowOpen and not comparisonViewer.waitForContinueKeyOrClose(1):
                break
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        # 4. Signal workers to stop and release capture and GUI windows cleanly.
        stopEvent.set()
        for workerThread in backgroundWorkerThreads:
            workerThread.join(timeout=2.0)
        videoCapture.release()
        comparisonViewer.closeViewerWindow()
        trajectoryViewer.closeViewerWindow()


if __name__ == "__main__":
    runYoloDepthPointCloudReconstruction()
