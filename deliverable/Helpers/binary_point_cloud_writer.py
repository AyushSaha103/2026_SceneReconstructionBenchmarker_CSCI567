"""Bounded-memory PLY/subset-array output with stable source point order."""

from pathlib import Path
import shutil

import numpy as np
from plyfile import PlyData


class BinaryPointCloudWriter:
    def __init__(self, filePath, sourceDtype):
        self.filePath = Path(filePath)
        self.fields = ["x", "y", "z"]
        if not set(self.fields).issubset(sourceDtype.names or ()):
            raise ValueError("Source point cloud lacks XYZ fields.")
        if {"red", "green", "blue"}.issubset(sourceDtype.names):
            self.fields += ["red", "green", "blue"]
        self.dtype = np.dtype([(field, "<f4" if field in ("x", "y", "z") else "u1") for field in self.fields])
        self.handle = self.filePath.open("xb")
        prefix = b"ply\nformat binary_little_endian 1.0\nelement vertex "
        self.countOffset = len(prefix)
        properties = "property float x\nproperty float y\nproperty float z\n"
        if "red" in self.fields:
            properties += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        self.handle.write(prefix + b"00000000000000000000\n" + properties.encode() + b"end_header\n")
        self.pointCount = 0

    def writePoints(self, records):
        """Append XYZ/native colors; never transform or downsample the reference."""
        output = np.empty(len(records), dtype=self.dtype)
        for field in self.fields:
            output[field] = records[field]
        output.tofile(self.handle)
        self.pointCount += len(output)

    def close(self):
        if not self.handle.closed:
            self.handle.seek(self.countOffset)
            self.handle.write(f"{self.pointCount:020d}".encode())
            self.handle.close()

    @staticmethod
    def finalizeArray(rawPath, outputPath, dtype, count):
        """Turn an appended binary stream into a portable, memory-mappable NPY."""
        rawPath, outputPath = Path(rawPath), Path(outputPath)
        dtype = np.dtype(dtype)
        if rawPath.stat().st_size != count*dtype.itemsize:
            raise ValueError("Point index/count stream has an unexpected byte count.")
        with outputPath.open("xb") as outputFile, rawPath.open("rb") as inputFile:
            np.lib.format.write_array_header_1_0(outputFile, {"descr": dtype.str, "fortran_order": False, "shape": (count,)})
            shutil.copyfileobj(inputFile, outputFile, length=1024*1024)
        rawPath.unlink()

    @staticmethod
    def exportIndexedPoints(sourceCloudPath, pointIdsPath, outputPath, chunkPointCount=250_000):
        """Materialize one compact frame view as PLY when a viewer needs it."""
        if chunkPointCount < 1:
            raise ValueError("chunkPointCount must be positive.")
        vertices = PlyData.read(sourceCloudPath, mmap="r")["vertex"].data
        indices = np.load(pointIdsPath, allow_pickle=False, mmap_mode="r")
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.unsignedinteger):
            raise ValueError("Expected a one-dimensional unsigned source-point index array.")
        writer = BinaryPointCloudWriter(outputPath, vertices.dtype)
        try:
            for start in range(0, len(indices), chunkPointCount):
                pointIds = indices[start:start+chunkPointCount]
                if len(pointIds) and int(pointIds.max()) >= len(vertices):
                    raise ValueError("Point index is outside the source cloud.")
                writer.writePoints(vertices[pointIds])
        except BaseException:
            writer.close()
            Path(outputPath).unlink()
            raise
        writer.close()
        return writer.pointCount
