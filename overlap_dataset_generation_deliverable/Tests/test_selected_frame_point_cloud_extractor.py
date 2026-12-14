"""On-disk point identity, union, per-frame views, input validation and atomicity."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from plyfile import PlyData

from Helpers.point_cloud_visibility import PointCloudVisibility
from Helpers.selected_frame_point_cloud_extractor import SelectedFramePointCloudExtractor
from Tests.point_cloud_fixture import PointCloudFixture


class SelectedFramePointCloudExtractorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = PointCloudFixture.createDataset(self.root)
        self.selection = PointCloudFixture.createSelection(self.dataset, self.root / "selection")

    def tearDown(self):
        self.temporary.cleanup()

    def createExtractor(self, chunk=2):
        return SelectedFramePointCloudExtractor(PointCloudVisibility(), pointChunkSize=chunk)

    def testUnionCountsNativeCoordinatesAndPerFramePly(self):
        output = self.root / "visible"
        result = self.createExtractor().extractSelectedFrameViews(self.selection, output, exportPerFramePointClouds=True)
        np.testing.assert_array_equal(np.load(output / "source_point_ids.npy"), [0, 1, 2, 6])
        np.testing.assert_array_equal(np.load(output / "visible_frame_counts.npy"), [2, 2, 2, 1])
        np.testing.assert_array_equal(np.load(output / result["frames"][0]["pointIdsFilePath"]), [0, 1, 2])
        np.testing.assert_array_equal(np.load(output / result["frames"][1]["pointIdsFilePath"]), [0, 1, 2, 6])
        source = PlyData.read(self.dataset.resolveDatasetPath("point_cloud/reference.ply"))["vertex"].data
        exported = PlyData.read(output / "visible_reference.ply")["vertex"].data
        np.testing.assert_array_equal(exported, source[[0, 1, 2, 6]])
        self.assertEqual(PlyData.read(output / result["frames"][0]["pointCloudFilePath"])["vertex"].count, 3)
        self.assertTrue((output / "index.html").is_file())
        self.assertEqual(result["combinedView"]["pointCount"], 4)
        with self.assertRaises(FileExistsError):
            self.createExtractor().extractSelectedFrameViews(self.selection, output)

    def testChunkSizeDoesNotChangePointIdsCountsOrCoordinates(self):
        for chunk, name in [(1, 'small'), (100, 'large')]:
            self.createExtractor(chunk).extractSelectedFrameViews(self.selection, self.root / name)
        for path in ['source_point_ids.npy', 'visible_frame_counts.npy', 'visible_reference.ply']:
            self.assertEqual((self.root/'small'/path).read_bytes(), (self.root/'large'/path).read_bytes())

    def testMinimumTwoViewsAndMonotonicUnion(self):
        self.createExtractor().extractSelectedFrameViews(self.selection, self.root/'two', minVisibleFrameCount=2)
        np.testing.assert_array_equal(np.load(self.root/'two/source_point_ids.npy'), [0,1,2])
        self.createExtractor().extractFrameView(self.dataset.datasetDirectory, 0, self.root/'single')
        self.createExtractor().extractSelectedFrameViews(self.selection, self.root/'both')
        self.assertTrue(set(np.load(self.root/'single/source_point_ids.npy')).issubset(set(np.load(self.root/'both/source_point_ids.npy'))))

    def testHashMismatchAndCoordinateMismatchAreRejected(self):
        original = (self.dataset.datasetDirectory/'dataset.json').read_text()
        (self.dataset.datasetDirectory/'dataset.json').write_text(original+' ')
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.createExtractor().extractSelectedFrameViews(self.selection, self.root/'bad')
        self.assertFalse((self.root/'bad').exists())
        (self.dataset.datasetDirectory/'dataset.json').write_text(original)
        self.dataset.manifest['evaluationPointCloud']['coordinateFrame']='different'
        with self.assertRaisesRegex(ValueError, 'coordinate'):
            self.createExtractor().extractDatasetViews(self.dataset, [0], self.root/'bad')

    def testUnknownFrameAndDepthBudgetCannotPublishPartialOutputs(self):
        with self.assertRaises(ValueError):
            self.createExtractor().extractDatasetViews(self.dataset, [99], self.root/'bad')
        extractor = SelectedFramePointCloudExtractor(PointCloudVisibility(), maxDepthMemoryBytes=1)
        with self.assertRaisesRegex(ValueError, 'memory'):
            extractor.extractSelectedFrameViews(self.selection, self.root/'bad')
        self.assertFalse((self.root/'bad').exists())

    def testEmptyVisibleCloudStillHasValidNpyPlyAndFrameMappings(self):
        for frame in self.dataset.frames:
            np.save(self.dataset.resolveDatasetPath(frame['depthFilePath']), np.full((5,7), 1., dtype=np.float32))
        output=self.root/'empty'
        result=self.createExtractor().extractSelectedFrameViews(self.selection, output, exportPerFramePointClouds=True)
        self.assertEqual(result['combinedView']['pointCount'],0)
        self.assertEqual(np.load(output/'source_point_ids.npy').shape,(0,))
        self.assertEqual(PlyData.read(output/'visible_reference.ply')['vertex'].count,0)
        self.assertTrue(all(view['visiblePointCount']==0 for view in result['frames']))


if __name__ == '__main__':
    unittest.main()
