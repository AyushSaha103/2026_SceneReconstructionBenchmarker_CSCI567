"""Fixed-target evaluation, disjoint assignments, separate archives, and verified resume."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from Helpers.parallax_experiment_dataset import ParallaxExperimentDataset
from Helpers.vggt_anchor_reconstruction_evaluator import VggtAnchorReconstructionEvaluator
from Helpers.vggt_full_experiment_runner import VggtFullExperimentRunner
from Tests.full_experiment_fixture import writeFullExperimentFixture
from Tests.parallax_set_fixture import FakeVggtModel
from merge_vggt_full_experiment import mergeExperimentParts
from prepare_full_experiment_data import prepareExperimentData


class FullExperimentTest(unittest.TestCase):
    def setUp(self):
        self.temporaryDirectory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporaryDirectory.name)
        self.datasetRoot = self.root / "source"
        self.assignmentsPath = writeFullExperimentFixture(self.datasetRoot)
        self.dataset = ParallaxExperimentDataset(self.datasetRoot, self.assignmentsPath)

    def tearDown(self):
        self.temporaryDirectory.cleanup()

    def predictionForTarget(self, target):
        height, width = target["height"], target["width"]
        camera = np.load(self.datasetRoot / "Inputs/A001/reference/camera.npz")
        return {"depth": np.full((height, width), 1.), "world_points": target["points"].reshape(height, width, 3) / 2,
                "world_to_camera": np.column_stack((np.eye(3), np.zeros(3))), "intrinsics": camera["intrinsics"]}

    def testFrozenProductionAssignmentsAndNotebooksHaveNoOverlap(self):
        repository = Path(__file__).resolve().parents[1]
        assignments = json.loads((repository / "Inputs/FullExperiment/assignments.json").read_text())
        allCases = [case for part in assignments["parts"].values() for case in part["caseIds"]]
        self.assertEqual(len(allCases), 1490)
        self.assertEqual(len(set(allCases)), 1490)
        self.assertEqual([len(part["anchorIds"]) for part in assignments["parts"].values()], [38, 37, 37, 37])
        for partId, owner in enumerate(("Connor", "Ayush", "Tony", "Jack"), start=1):
            notebook = json.loads((repository / f"Colab/full_experiment_part_{partId}_of_4_{owner.lower()}.ipynb").read_text())
            code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
            ast.parse(code)
            self.assertIn(f"PART_ID = {partId}", code)
            self.assertIn(f'OWNER_NAME = "{owner}"', code)
            self.assertIn("--rgb-archive", code)
            self.assertIn("--ground-truth-archive", code)

    def testAnchorTargetUsesCommonMaskAcrossEveryCondition(self):
        target = self.dataset.readAnchorTarget("A001")
        columns, rows = target["pixels"].T
        expected = (columns % 8 == 0) & (rows % 8 == 0) & ~((rows == 0) & ((columns == 0) | (columns == 8)))
        np.testing.assert_array_equal(target["sharedPoints"], expected)
        np.testing.assert_allclose(self.dataset.readAnchorTarget("A002")["points"], target["points"], atol=1e-6)

    def testPointScoresUseExactPixelPairsAndAllAlignmentOutliers(self):
        target = self.dataset.readAnchorTarget("A001")
        prediction = self.predictionForTarget(target)
        exact = VggtAnchorReconstructionEvaluator.scoreAnchorPrediction(prediction, target)
        for row in exact:
            self.assertLess(row["pointMeanErrorCm"], 1e-4)
            self.assertEqual(row["coverage"], 1.)
        prediction["world_points"][0, 2:6, 0] += 1.
        scored = VggtAnchorReconstructionEvaluator.scoreAnchorPrediction(prediction, target)
        pointRow = next(row for row in scored if row["output"] == "point_head")
        self.assertGreater(pointRow["pointMeanErrorCm"], .1)
        self.assertLess(pointRow["pointMedianErrorCm"], .01)
        self.assertAlmostEqual(scored[0]["depthAbsoluteRelativeError"], 0., places=5)

    def testMissingPredictionsCannotSilentlyImprovePrimaryError(self):
        target = self.dataset.readAnchorTarget("A001")
        prediction = self.predictionForTarget(target)
        prediction["world_points"][1, 1] = np.nan
        row = VggtAnchorReconstructionEvaluator.scoreAnchorPrediction(prediction, target)[1]
        self.assertEqual(row["status"], "partial_predictions")
        self.assertLess(row["coverage"], 1.)
        self.assertIsNone(row["pointMeanErrorCm"])
        self.assertIsNotNone(row["finitePointMeanErrorCm"])

    def writeArchives(self):
        rgbPath, gtPath = self.root / "rgb.zip", self.root / "gt.zip"
        files = []
        with zipfile.ZipFile(rgbPath, "w") as rgb, zipfile.ZipFile(gtPath, "w") as groundTruth:
            for path in self.datasetRoot.rglob("*"):
                if not path.is_file() or path == self.assignmentsPath:
                    continue
                relative = path.relative_to(self.datasetRoot).as_posix()
                data = path.read_bytes()
                if "/rgb/" in relative or relative == "dataset_manifest.json":
                    rgb.writestr("rgb_wrapper/" + relative, data)
                if "/rgb/" not in relative:
                    groundTruth.writestr(relative, data)
                    files.append({"path": relative, "sha256": hashlib.sha256(data).hexdigest()})
            groundTruth.writestr("ground_truth_bundle_manifest.json", json.dumps({"planId": self.dataset.manifest["planId"], "files": files}))
        return rgbPath, gtPath

    def testSeparateArchivesNormalizeWrappersAndExtractOnlyAssignedAnchors(self):
        rgb, gt = self.writeArchives()
        destination = self.root / "prepared"
        report = prepareExperimentData(rgb, gt, destination, 1, self.assignmentsPath)
        self.assertEqual(report["imageCount"], 100)
        self.assertEqual(sorted(path.name for path in (destination / "Inputs").iterdir()), ["A001"])
        target = ParallaxExperimentDataset(destination, self.assignmentsPath).readAnchorTarget("A001")
        self.assertEqual(len(target["points"]), 28 * 14)
        # Rerunning validates and reuses the local extraction.
        prepareExperimentData(rgb, gt, destination, 1, self.assignmentsPath)

    def testRgbOnlyReducedManifestIsBoundToOriginalDataset(self):
        rgb, gt = self.writeArchives()
        with zipfile.ZipFile(rgb) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        manifest = json.loads(members["rgb_wrapper/dataset_manifest.json"])
        manifest["sourceDatasetManifestSha256"] = self.dataset.manifestHash
        manifest["packageKind"] = "rgb_only_inference"
        members["rgb_wrapper/dataset_manifest.json"] = json.dumps(manifest).encode()
        with zipfile.ZipFile(rgb, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        self.assertEqual(prepareExperimentData(rgb, gt, self.root / "reduced", 1, self.assignmentsPath)["imageCount"], 100)

    def testMismatchedRgbArchiveIsRejected(self):
        rgb, gt = self.writeArchives()
        with zipfile.ZipFile(rgb) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        members["rgb_wrapper/Inputs/A001/sets/set_00/rgb/00.png"] = b"wrong image"
        with zipfile.ZipFile(rgb, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepareExperimentData(rgb, gt, self.root / "bad", 1, self.assignmentsPath)

    def testInferenceOnlyThenCpuEvaluationWithoutCheckpointOrCuda(self):
        nativeRoot = self.root / "native"
        assignments = writeFullExperimentFixture(nativeRoot, nativeSize=True)
        checkpoint = self.root / "checkpoint.pt"
        checkpoint.write_bytes(b"synthetic weights")
        arguments = dict(datasetRoot=nativeRoot, assignmentsPath=assignments, outputRoot=self.root / "results",
                         localWorkRoot=self.root / "work", checkpointPath=checkpoint, partId=1, owner="Alice",
                         device="cpu", precision="float32", model=FakeVggtModel(sceneScale=.5), codeRevision="original")
        with patch.object(VggtAnchorReconstructionEvaluator, "scoreAnchorPrediction", side_effect=AssertionError("GPU stage must not score")):
            result = VggtFullExperimentRunner.runPart(**arguments, inferenceOnly=True)
        self.assertTrue(result["inferenceComplete"])
        self.assertFalse(result["complete"])
        partRoot = self.root / "results/part_1_of_4"
        self.assertEqual(len(list(partRoot.glob("cases/*/prediction_receipt.json"))), 10)
        self.assertFalse(list(partRoot.glob("cases/*/metrics.json")))
        manifestBefore = (partRoot / "run_manifest.json").read_bytes()
        checkpoint.unlink()
        # Simulate CPU scoring of original CUDA/FP16 predictions with updated setup code.
        cpuArguments = {**arguments, "device": "cuda", "precision": "float16", "model": None, "codeRevision": "new-evaluation-entrypoint"}
        with patch("torch.cuda.is_available", side_effect=AssertionError("CPU scoring must not probe CUDA")), \
             patch("torch.cuda.empty_cache", side_effect=AssertionError("CPU scoring must not call CUDA")), \
             patch.object(VggtFullExperimentRunner, "configuration", side_effect=AssertionError("Must reuse inference identity")), \
             patch("Helpers.vggt_full_experiment_runner.VggtFrameBatchInferenceRunner.loadVggtModel", side_effect=AssertionError("Must not load VGGT")):
            evaluated = VggtFullExperimentRunner.runPart(**cpuArguments, evaluateOnly=True)
        self.assertTrue(evaluated["complete"])
        self.assertEqual((partRoot / "run_manifest.json").read_bytes(), manifestBefore)
        self.assertEqual(len(list(partRoot.glob("cases/*/metrics.json"))), 10)
        # Missing/corrupt predictions must fail rather than silently infer during CPU scoring.
        (partRoot / "cases/A001_set_00/anchor_prediction.npz").write_bytes(b"corrupt")
        result = VggtFullExperimentRunner.runPart(**cpuArguments, evaluateOnly=True)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["failures"]), 1)

    def testVerifiedResumeAndCorruptPredictionRepair(self):
        nativeRoot = self.root / "native"
        assignments = writeFullExperimentFixture(nativeRoot, nativeSize=True)
        checkpoint = self.root / "test_checkpoint.pt"
        checkpoint.write_bytes(b"synthetic checkpoint identity; model is supplied directly")
        model = FakeVggtModel(sceneScale=.5)
        arguments = dict(datasetRoot=nativeRoot, assignmentsPath=assignments, outputRoot=self.root / "results", localWorkRoot=self.root / "work", checkpointPath=checkpoint, partId=1, owner="Alice", device="cpu", precision="float32", model=model, codeRevision="test")
        first = VggtFullExperimentRunner.runPart(**arguments)
        self.assertTrue(first["complete"])
        with patch.object(model, "forward", side_effect=AssertionError("Resume must not infer")):
            self.assertTrue(VggtFullExperimentRunner.runPart(**arguments)["complete"])
        prediction = self.root / "results/part_1_of_4/cases/A001_set_00/anchor_prediction.npz"
        prediction.write_bytes(b"interrupted or corrupt persistent copy")
        with patch.object(model, "forward", wraps=model.forward) as forward:
            self.assertTrue(VggtFullExperimentRunner.runPart(**arguments)["complete"])
            self.assertEqual(forward.call_count, 1)
        with self.assertRaisesRegex(ValueError, "different owner"):
            VggtFullExperimentRunner.runPart(**{**arguments, "owner": "Bob"})
        partRoot = self.root / "results/part_1_of_4"
        with self.assertRaisesRegex(ValueError, "Incomplete experiment"):
            mergeExperimentParts([partRoot], self.root / "merge", assignmentsPath=assignments)
        report = mergeExperimentParts([partRoot], self.root / "merge", allowPartial=True, assignmentsPath=assignments)
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["missingCases"]), 30)
        with self.assertRaisesRegex(ValueError, "Duplicate part"):
            mergeExperimentParts([partRoot, partRoot], self.root / "duplicate", allowPartial=True, assignmentsPath=assignments)
        # The merger operates on small result packages: raw prediction NPZs need not be copied.
        partRoots = [partRoot]
        assignmentData = json.loads(assignments.read_text())
        originalManifest = json.loads((partRoot / "run_manifest.json").read_text())
        for partId in (2, 3, 4):
            otherRoot = self.root / "results" / f"part_{partId}_of_4"
            otherManifest = {**originalManifest, "part": partId, **assignmentData["parts"][str(partId)]}
            VggtFullExperimentRunner.writeJson(otherRoot / "run_manifest.json", otherManifest)
            for caseId in otherManifest["caseIds"]:
                sourceId = "A001_set_" + caseId.rsplit("_", 1)[1]
                sourceRoot = partRoot / "cases" / sourceId
                result = copy.deepcopy(json.loads((sourceRoot / "metrics.json").read_text()))
                result["identity"]["caseId"] = caseId
                for row in result["rows"]:
                    row.update(caseId=caseId, anchorId=caseId.split("_set_")[0], part=partId)
                receipt = json.loads((sourceRoot / "prediction_receipt.json").read_text())
                receipt["identity"] = result["identity"]
                VggtFullExperimentRunner.writeJson(otherRoot / "cases" / caseId / "metrics.json", result)
                VggtFullExperimentRunner.writeJson(otherRoot / "cases" / caseId / "prediction_receipt.json", receipt)
            partRoots.append(otherRoot)
        complete = mergeExperimentParts(partRoots, self.root / "complete_merge", assignmentsPath=assignments)
        self.assertTrue(complete["complete"])
        self.assertEqual(complete["availableCaseCount"], 40)
        otherManifest["configuration"]["precision"] = "different_precision"
        otherManifest["configurationHash"] = hashlib.sha256(json.dumps(otherManifest["configuration"], sort_keys=True).encode()).hexdigest()
        VggtFullExperimentRunner.writeJson(partRoots[-1] / "run_manifest.json", otherManifest)
        with self.assertRaisesRegex(ValueError, "configurations differ"):
            mergeExperimentParts(partRoots, self.root / "mixed", assignmentsPath=assignments)


if __name__ == "__main__":
    unittest.main()
