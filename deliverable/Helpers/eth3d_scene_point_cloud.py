"""Merge native ETH3D laser scans into the calibrated scene coordinate frame."""

from pathlib import Path
import xml.etree.ElementTree as elementTree

import numpy as np
from plyfile import PlyData


class Eth3dScenePointCloud:
    """Stream transformed points to PLY without loading a scene into RAM."""

    @staticmethod
    def readScanTransforms(alignmentPath):
        """MeshLab MLMatrix44 maps each native scan into the common world."""
        scans = []
        for mesh in elementTree.parse(alignmentPath).getroot().iter("MLMesh"):
            transform = np.fromstring(mesh.findtext("MLMatrix44", ""), sep=" ")
            if transform.size != 16 or not np.isfinite(transform).all():
                raise ValueError(f"Invalid scan transform in {alignmentPath}")
            transform = transform.reshape(4, 4)
            if not np.allclose(transform[3], [0, 0, 0, 1]):
                raise ValueError("Expected an affine scan-to-world transform.")
            scanPath = (Path(alignmentPath).parent / mesh.attrib["filename"]).resolve()
            if not scanPath.is_file():
                raise FileNotFoundError(scanPath)
            scans.append({"filePath": scanPath, "scanToWorldMatrix": transform})
        if not scans:
            raise ValueError(f"No scans listed in {alignmentPath}")
        return scans

    @staticmethod
    def mergeAlignedScans(alignmentPath, outputPath, chunkPointCount=250_000):
        """Preserve every point and available RGB, applying each transform once.

        Native PCL camera elements and normals are not exported. The result is
        an independent laser reference in scene world coordinates, not a cloud
        derived from the input images. No voxel filtering is applied.
        """
        if chunkPointCount < 1:
            raise ValueError("chunkPointCount must be positive.")
        scans = Eth3dScenePointCloud.readScanTransforms(alignmentPath)
        pointCount, allHaveColor = 0, True
        for scan in scans:
            vertex = PlyData.read(scan["filePath"], mmap="r")["vertex"]
            if not {"x", "y", "z"}.issubset(vertex.data.dtype.names):
                raise ValueError(f"Scan lacks XYZ: {scan['filePath']}")
            pointCount += vertex.count
            allHaveColor &= {"red", "green", "blue"}.issubset(vertex.data.dtype.names)
        pointType = np.dtype([(axis, "<f4") for axis in ("x", "y", "z")]
                             + ([(channel, "u1") for channel in ("red", "green", "blue")] if allHaveColor else []))
        header = ("ply\nformat binary_little_endian 1.0\n"
                  "comment ETH3D native laser scans transformed by scan_alignment.mlp\n"
                  f"element vertex {pointCount}\nproperty float x\nproperty float y\nproperty float z\n"
                  + ("property uchar red\nproperty uchar green\nproperty uchar blue\n" if allHaveColor else "")
                  + "end_header\n")
        with Path(outputPath).open("xb") as outputFile:
            outputFile.write(header.encode("ascii"))
            for scan in scans:
                vertices = PlyData.read(scan["filePath"], mmap="r")["vertex"].data
                transform = scan["scanToWorldMatrix"]
                for startIndex in range(0, len(vertices), chunkPointCount):
                    chunk = vertices[startIndex:startIndex+chunkPointCount]
                    nativePoints = np.column_stack([chunk[axis] for axis in ("x", "y", "z")]).astype(np.float64)
                    if not np.isfinite(nativePoints).all():
                        raise ValueError(f"Nonfinite native scan points: {scan['filePath']}")
                    worldPoints = nativePoints @ transform[:3, :3].T + transform[:3, 3]
                    outputRecords = np.empty(len(chunk), dtype=pointType)
                    for axisIndex, axis in enumerate(("x", "y", "z")):
                        outputRecords[axis] = worldPoints[:, axisIndex]
                    if allHaveColor:
                        for channel in ("red", "green", "blue"):
                            outputRecords[channel] = chunk[channel]
                    outputRecords.tofile(outputFile)
        return {"pointCount": pointCount, "hasColor": bool(allHaveColor),
                "independentGroundTruth": True, "coordinateFrame": "eth3d_scene_world",
                "alignmentApplied": True, "downsampled": False,
                "sourceScans": [{"filePath": str(scan["filePath"]),
                                 "scanToWorldMatrix": scan["scanToWorldMatrix"].tolist()} for scan in scans]}
