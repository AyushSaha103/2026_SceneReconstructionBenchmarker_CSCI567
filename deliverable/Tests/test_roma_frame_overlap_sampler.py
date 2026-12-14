"""Selection-policy regressions use deterministic controlled pair scores."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Helpers.roma_frame_overlap_sampler import RomaFrameOverlapSampler


class ControlledPairScorer:
    def __init__(self, scores):
        self.scores = scores
        self.parameters = {"minValidDepthFraction": .3}

    def scoreFramePair(self, first, second):
        score = self.scores[(first["number"], second["number"])]
        return {"overlap": score, "reliable": score is not None}


class ControlledFrameDataset:
    def __init__(self, root, frameCount):
        self.datasetDirectory = root / "dataset"
        self.datasetDirectory.mkdir()
        (self.datasetDirectory / "dataset.json").write_text("{}")
        (self.datasetDirectory / "frames.jsonl").write_text("fixture")
        self.manifest = {"framesFilePath": "frames.jsonl"}
        self.frames = [{"frameNumber": index, "eligibleForOverlap": True, "rgbFilePath": f"{index}.png"}
                       for index in range(frameCount)]
        for frame in self.frames:
            (self.datasetDirectory / frame["rgbFilePath"]).write_bytes(b"fixture RGB copied unchanged")

    def resolveDatasetPath(self, path):
        return self.datasetDirectory / path

    def loadFrameGeometry(self, frame, scorer):
        return {"depth": torch.from_numpy(np.ones((2, 2))), "number": frame["frameNumber"]}


class RomaFrameOverlapSamplerTests(unittest.TestCase):
    def setUp(self):
        self.temporaryDirectory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporaryDirectory.name)

    def tearDown(self):
        self.temporaryDirectory.cleanup()

    def testEarlierBracketChoiceReplaysLookaheadAgainstNewAnchor(self):
        dataset = ControlledFrameDataset(self.root, 4)
        scorer = ControlledPairScorer({(0, 1): .85, (0, 2): .65, (1, 2): .98, (1, 3): .8})
        result = RomaFrameOverlapSampler(scorer).sampleDatasetFrames(dataset, self.root / "output")
        self.assertEqual([frame["frameRecord"]["frameNumber"] for frame in result["selectedFrames"]], [0, 1, 3])
        self.assertEqual(result["selectedFrames"][1]["selectionReason"], "closer_frame_before_crossing")
        self.assertFalse(result["selectedFrames"][1]["withinTargetTolerance"])
        comparisons = [json.loads(line) for line in (self.root / "output/pair_scores.jsonl").read_text().splitlines()]
        self.assertIn((1, 2), [(pair["anchorFrameNumber"], pair["candidateFrameNumber"]) for pair in comparisons])

    def testUnknownMeasurementsAreSkippedAndFinalEndpointIsNotForced(self):
        dataset = ControlledFrameDataset(self.root, 4)
        scorer = ControlledPairScorer({(0, 1): None, (0, 2): .8, (2, 3): .99})
        result = RomaFrameOverlapSampler(scorer).sampleDatasetFrames(dataset, self.root / "output")
        self.assertEqual([frame["frameRecord"]["frameNumber"] for frame in result["selectedFrames"]], [0, 2])
        self.assertEqual(result["trailingEligibleFramesNotSelected"], 1)
        with self.assertRaises(FileExistsError):
            RomaFrameOverlapSampler(scorer).sampleDatasetFrames(dataset, self.root / "output")

    def testTargetOneStillMeasuresRatherThanKeepingEveryFrame(self):
        dataset = ControlledFrameDataset(self.root, 2)
        scorer = ControlledPairScorer({(0, 1): None})
        result = RomaFrameOverlapSampler(scorer).sampleDatasetFrames(dataset, self.root / "output", targetOverlap=1.)
        self.assertEqual(result["selectedFrameCount"], 1)
        self.assertEqual(result["comparisonCount"], 1)

    def testStrictModeSkipsMissedCrossingsAndAcceptsLaterToleranceHit(self):
        dataset = ControlledFrameDataset(self.root, 4)
        scorer = ControlledPairScorer({(0, 1): .9, (0, 2): .6, (0, 3): .8})
        result = RomaFrameOverlapSampler(scorer).sampleDatasetFrames(dataset, self.root/'output', requireTargetTolerance=True)
        self.assertEqual([frame['frameRecord']['frameNumber'] for frame in result['selectedFrames']], [0,3])
        self.assertTrue(result['selectedFrames'][1]['withinTargetTolerance'])

    def testStrictModeReportsShortSetWhenNoTargetIsAvailable(self):
        dataset = ControlledFrameDataset(self.root, 3)
        scorer = ControlledPairScorer({(0, 1): .9, (0, 2): .6})
        result = RomaFrameOverlapSampler(scorer).sampleDatasetFrames(dataset, self.root/'output', requireTargetTolerance=True)
        self.assertEqual(result['selectedFrameCount'], 1)
        self.assertEqual(result['trailingEligibleFramesNotSelected'], 2)


if __name__ == "__main__":
    unittest.main()
