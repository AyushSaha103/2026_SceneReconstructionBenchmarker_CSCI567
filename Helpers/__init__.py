"""Helper modules for frame sampling, comparison viewing, 3D visualization, point cloud alignment and comparison, and scene reconstruction.

Each class loads on first use, so importing one helper does not pull in every other helper's
dependencies (the YOLO helper's ultralytics is not installed on a VGGT-only machine such as Colab).
`from Helpers import YoloDepthPointCloudReconstructor` still works as before.
"""

from importlib import import_module

_MODULE_NAME_BY_CLASS_NAME = {
    "ConcatenatedVideoFrameViewer": "concatenated_video_frame_viewer",
    "ConstantIntervalVideoFrameSampler": "constant_interval_video_frame_sampler",
    "PointCloudAlignmentAndChamferComparator": "point_cloud_alignment_and_chamfer_comparator",
    "PointCloudAndCameraTrajectoryViewer": "point_cloud_and_camera_trajectory_viewer",
    "YoloDepthPointCloudReconstructor": "yolo_depth_point_cloud_reconstructor",
}

__all__ = list(_MODULE_NAME_BY_CLASS_NAME)


def __getattr__(className: str):
    if className not in _MODULE_NAME_BY_CLASS_NAME:
        raise AttributeError(f"module {__name__!r} has no attribute {className!r}")
    return getattr(import_module(f".{_MODULE_NAME_BY_CLASS_NAME[className]}", __name__), className)
