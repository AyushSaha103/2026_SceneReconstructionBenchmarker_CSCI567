"""Combined sampler table/path integrity with real reference visibility."""

import hashlib
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from Helpers.eth3d_frame_sampler import Eth3dFrameSampler
from Helpers.point_cloud_visibility import PointCloudVisibility
from Helpers.roma_depth_overlap_scorer import RomaDepthOverlapScorer
from Helpers.selected_frame_point_cloud_extractor import SelectedFramePointCloudExtractor
from Tests.point_cloud_fixture import PointCloudFixture
from extract_frame_point_cloud import extractFramePointCloud


class DeterministicScorer(RomaDepthOverlapScorer):
    def scoreFramePair(self, first, second):
        return {'overlap': .8, 'reliable': True}


class Eth3dFrameSamplerTests(unittest.TestCase):
    def testRepositoryRelativePathsIgnoreWorkingDirectory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dataset = PointCloudFixture.createDataset(root)
            unrelatedDirectory = root / 'unrelated'
            unrelatedDirectory.mkdir()
            originalDirectory = Path.cwd()
            os.chdir(unrelatedDirectory)
            try:
                sampler = Eth3dFrameSampler('normalized', DeterministicScorer(pixelSampleStride=1),
                                            SelectedFramePointCloudExtractor(PointCloudVisibility(), pointChunkSize=2),
                                            repositoryRoot=root)
                self.assertEqual(sampler.resolveDatasetDirectory('normalized/delivery_area'), dataset.datasetDirectory)
                self.assertEqual(sampler.resolveDatasetDirectory('normalized/delivery_area/camera_4'), dataset.datasetDirectory)
                result = sampler.sampleFramesWithPointCloudViews('delivery_area', .8, 'run')
                self.assertEqual(Path(result['outputDirectory']), root / 'run')
                self.assertTrue((root / 'run/sampled_frames.json').is_file())
                with patch('extract_frame_point_cloud.REPO_ROOT', root):
                    extractFramePointCloud('normalized/delivery_area/camera_4', 0, 'single')
                self.assertTrue((root / 'single/visibility_manifest.json').is_file())
                self.assertEqual(list(unrelatedDirectory.iterdir()), [])
            finally:
                os.chdir(originalDirectory)

    def testCombinedManifestHasExactFrameCloudAssociations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = PointCloudFixture.createDataset(root)
            sampler = Eth3dFrameSampler(root/'normalized', DeterministicScorer(pixelSampleStride=1),
                                        SelectedFramePointCloudExtractor(PointCloudVisibility(), pointChunkSize=2))
            output = root/'run'
            result = sampler.sampleFramesWithPointCloudViews('delivery_area', .8, output)
            self.assertEqual(result['selectedFrameCount'], 2)
            self.assertTrue(result['hasMultipleFrames'])
            self.assertEqual(result['combinedView']['pointCount'], 4)
            for row in result['selectedFrames']:
                for key in ['rgbFilePath', 'depthFilePath', 'sourceCloudFilePath', 'visiblePointIdsFilePath']:
                    self.assertTrue((output/row[key]).is_file())
                self.assertEqual(len(np.load(output/row['visiblePointIdsFilePath'])), row['visiblePointCount'])
            visibility = json.loads((output/result['visibilityManifestFilePath']).read_text())
            self.assertEqual(visibility['selectionManifest']['sha256'], hashlib.sha256((output/result['selectionManifestFilePath']).read_bytes()).hexdigest())
            self.assertEqual((output/result['sourceDatasetDirectory']).resolve(), dataset.datasetDirectory)
            with self.assertRaises(ValueError):
                sampler.resolveDatasetDirectory('Bonn_static')

    def testFailedCloudStageDoesNotLeaveAnApparentlyCompleteSample(self):
        class FailedExtractor:
            def extractSelectedFrameViews(self, *args):
                raise ValueError('simulated cloud-stage failure')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            PointCloudFixture.createDataset(root)
            sampler=Eth3dFrameSampler(root/'normalized', DeterministicScorer(pixelSampleStride=1), FailedExtractor())
            with self.assertRaisesRegex(ValueError,'cloud-stage'):
                sampler.sampleFramesWithPointCloudViews('delivery_area', .8, root/'failed')
            self.assertFalse((root/'failed').exists())
            self.assertEqual(list(root.glob('.failed_*')),[])

    def testDatasetAndResultsCanMoveTogetherWithoutBrokenReferences(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            original=root/'original'
            PointCloudFixture.createDataset(original)
            sampler=Eth3dFrameSampler(original/'normalized', DeterministicScorer(pixelSampleStride=1),
                                      SelectedFramePointCloudExtractor(PointCloudVisibility(), pointChunkSize=2))
            sampler.sampleFramesWithPointCloudViews('delivery_area', .8, original/'run')
            relocated=root/'relocated'
            shutil.move(original, relocated)
            manifest=json.loads((relocated/'run/sampled_frames.json').read_text())
            for row in manifest['selectedFrames']:
                for key in ['rgbFilePath','depthFilePath','sourceCloudFilePath','visiblePointIdsFilePath']:
                    resolved=(relocated/'run'/row[key]).resolve()
                    self.assertTrue(resolved.is_file())
                    self.assertTrue(resolved.is_relative_to(relocated.resolve()))


if __name__ == '__main__':
    unittest.main()
