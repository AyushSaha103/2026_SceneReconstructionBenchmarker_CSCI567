import ast
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from Dust3r_baseline.common import (
    claim, fingerprint, read_json, save_prediction, verified_prediction, write_json,
)
from Dust3r_baseline.geometry import common_target, coordinates, image_transform, restore_original_grid


def plane_prediction(model_grid=True):
    matrix, shape = image_transform(518, 392)
    width, height = 518, 392
    focal = (width / 2) / np.tan(.6)  # same known camera as the existing synthetic fixture
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
    if model_grid:
        intrinsics = matrix @ intrinsics
        height, width = shape
    v, u = np.indices((height, width))
    points = np.stack(((u - intrinsics[0, 2]) / intrinsics[0, 0],
                       (v - intrinsics[1, 2]) / intrinsics[1, 1], np.ones_like(u)), axis=-1)
    return {"depth": np.ones((height, width)), "world_points": points.astype(np.float32),
            "world_to_camera": np.column_stack((np.eye(3), np.zeros(3))), "intrinsics": intrinsics}


class GeometryAndPersistenceTest(unittest.TestCase):
    def testPixelCentersDepthAndIntrinsics(self):
        source = plane_prediction()
        restored = restore_original_grid(source)
        _, _, valid = coordinates(518, 392)
        np.testing.assert_allclose(restored["depth"][valid], 1.)
        np.testing.assert_allclose(restored["intrinsics"], plane_prediction(False)["intrinsics"], atol=1e-12)
        np.testing.assert_allclose(restored["world_points"][valid], plane_prediction(False)["world_points"][valid], atol=2e-7)
        self.assertTrue(np.isnan(restored["depth"][~valid]).all())
        # An affine ramp detects swaps, crop offsets, and half-pixel mapping errors.
        _, coords, _ = coordinates(518, 392)
        y, x = np.indices(source["depth"].shape)
        source["depth"] = 3 * x + 5 * y + 7.
        actual = restore_original_grid(source)["depth"]
        np.testing.assert_allclose(actual[valid], (3 * coords[1] + 5 * coords[0] + 7)[valid])
        with self.assertRaisesRegex(ValueError, "518x392"):
            image_transform(512, 384)

    def testCommonTargetDoesNotFilterPredictionFailures(self):
        v, u = np.indices((392, 518))
        pixels = np.stack((u, v), axis=-1).reshape(-1, 2)
        target = {"width": 518, "height": 392, "identity": "known-target", "pixels": pixels,
                  "points": np.ones((len(pixels), 3)), "depth": np.ones(len(pixels)),
                  "sharedPoints": (pixels[:, 0] % 8 == 0) & (pixels[:, 1] % 8 == 0)}
        cropped = common_target(target)
        self.assertEqual(len(cropped["points"]), 199692)
        self.assertNotEqual(cropped["identity"], target["identity"])
        self.assertEqual(len(target["points"]), 203056)
        # Original stride-8 membership is retained, not recomputed after cropping.
        cols, rows = cropped["pixels"].T
        np.testing.assert_array_equal(cropped["sharedPoints"], (cols % 8 == 0) & (rows % 8 == 0))

    def testPredictionIntegrityAndOwnership(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity = {"caseId": "A001_set_00", "configurationHash": "fixed"}
            save_prediction(root, plane_prediction(), identity, {"forwardSeconds": 1.})
            self.assertIsNotNone(verified_prediction(root, identity))
            with self.assertRaisesRegex(ValueError, "different inputs"):
                verified_prediction(root, {**identity, "configurationHash": "changed"})
            (root / "anchor_prediction.npz").write_bytes(b"interrupted copy")
            self.assertIsNone(verified_prediction(root, identity))
            claim(root / "manifest.json", {"owner": "Connor"})
            with self.assertRaisesRegex(ValueError, "identity/settings changed"):
                claim(root / "manifest.json", {"owner": "Other"})

    def testNotebookSyntaxAndDefaults(self):
        notebook = read_json(Path(__file__).parents[1] / "dust3r_part_1_colab.ipynb")
        code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        ast.parse(code)
        self.assertIn("PART_ID = 1", code)
        self.assertIn("PILOT_ONLY = True", code)
        self.assertIn("--vggt-part-root", code)

    def testEmptyComparisonDoesNotLeaveOldPlotsOrTables(self):
        from Dust3r_baseline.report import write_tables_and_plot
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = ("metrics.csv", "baseline_summary.csv", "anchor_paired_changes.csv", "baseline_curves.png")
            for name in names:
                (root / name).write_text("old results")
            write_tables_and_plot(root, [], "No matching cases")
            self.assertEqual(read_json(root / "metrics.json"), [])
            self.assertFalse(any((root / name).exists() for name in names))


class ExperimentIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Tests.full_experiment_fixture import writeFullExperimentFixture
        from Helpers.parallax_experiment_dataset import ParallaxExperimentDataset
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        dataset_root = cls.root / "dataset"
        assignments = writeFullExperimentFixture(dataset_root, nativeSize=True)
        cls.dataset = ParallaxExperimentDataset(dataset_root, assignments)
        cls.model_dir = cls.root / "model"
        cls.model_dir.mkdir()
        (cls.model_dir / "config.json").write_text("{}")
        (cls.model_dir / "model.safetensors").write_bytes(b"synthetic model; never loaded")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def testGpuStageResumeCpuScoringAndPairedReport(self):
        from Dust3r_baseline.run import infer_part, evaluate_part, PAIR_GRAPH
        from Dust3r_baseline.report import write_reports
        from Helpers.vggt_anchor_reconstruction_evaluator import VggtAnchorReconstructionEvaluator as Scorer
        from export_vggt_full_experiment import exportResultPackage
        import open3d as o3d
        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            output = Path(temporary) / "dust3r"
            part = output / "part_1_of_4"
            timings = {"forwardSeconds": .25, "globalAlignmentSeconds": .75, "reconstructionSeconds": 1.}
            arguments = dict(dataset=self.dataset, output_root=output, part_id=1, owner="Connor",
                             upstream_root="unused", model_dir=self.model_dir, model=object())
            with patch("Dust3r_baseline.run.check_upstream", return_value=Path("/unused")), \
                 patch.object(Scorer, "scoreAnchorPrediction", side_effect=AssertionError("GPU stage must not score")):
                first = infer_part(**arguments, reconstruct_fn=lambda paths, model: (plane_prediction(), timings))
                self.assertTrue(first["inferenceComplete"])
                config = read_json(part / "run_manifest.json")["configuration"]
                self.assertEqual(config["pairGraph"], PAIR_GRAPH)
                self.assertTrue(config["symmetrizePairs"])
                self.assertFalse(list(part.glob("cases/*/metrics.json")))
                def must_not_reconstruct(*args):
                    raise AssertionError("Resume must reuse predictions")
                self.assertTrue(infer_part(**arguments, reconstruct_fn=must_not_reconstruct)["inferenceComplete"])
                (part / "cases/A001_set_00/anchor_prediction.npz").write_bytes(b"interrupted prediction")
                with patch("Dust3r_baseline.run.reconstruct", return_value=(plane_prediction(), timings)) as repair:
                    self.assertTrue(infer_part(**arguments, reconstruct_fn=repair)["inferenceComplete"])
                    self.assertEqual(repair.call_count, 1)
            vggt = Path(temporary) / "vggt"
            base_configuration = {"datasetManifestSha256": self.dataset.manifestHash,
                                  "assignmentsSha256": fingerprint(self.dataset.assignments),
                                  "protocol": Scorer.PROTOCOL_VERSION, "alignment": Scorer.ALIGNMENT_SETTINGS,
                                  "numpyVersion": np.__version__, "open3dVersion": o3d.__version__}
            case_ids = self.dataset.assignments["parts"]["1"]["caseIds"]
            reference_manifest = {"part": 1, "owner": "Connor", "caseIds": case_ids,
                                  "configuration": base_configuration, "configurationHash": fingerprint(base_configuration)}
            write_json(vggt / "run_manifest.json", reference_manifest)
            original_target = self.dataset.readAnchorTarget("A001")
            for case_id in case_ids:
                identity = {"caseId": case_id, "configurationHash": reference_manifest["configurationHash"],
                            "inputIdentity": self.dataset.caseInputIdentity(case_id), "targetIdentity": original_target["identity"]}
                save_prediction(vggt / "cases" / case_id, plane_prediction(False), identity, {"forwardSeconds": .2})
            # CPU scoring must not access CUDA or the model/checkpoint.
            (self.model_dir / "model.safetensors").rename(self.model_dir / "temporarily_hidden")
            try:
                with patch("torch.cuda.is_available", side_effect=AssertionError("CPU must not probe CUDA")), \
                     patch("torch.cuda.synchronize", side_effect=AssertionError("CPU must not synchronize CUDA")):
                    scored = evaluate_part(self.dataset, output, 1, "Connor", vggt_part_root=vggt)
                self.assertTrue(scored["complete"])
                baseline = read_json(part / "report/metrics.json")
                paired = read_json(part / "comparison/report/metrics.json")
                self.assertEqual(len(baseline), 10)
                self.assertEqual(len(paired), 20)
                self.assertEqual({row["output"] for row in paired}, {"depth_camera"})
                self.assertEqual({row["model"] for row in paired}, {"VGGT", "DUSt3R"})
                self.assertTrue(read_json(part / "comparison/report/completion.json")["complete"])
                self.assertTrue((part / "comparison/report/baseline_curves.png").is_file())
                self.assertEqual(baseline[0]["targetPointCount"], 199692)
                self.assertEqual(baseline[0]["reconstructionSeconds"], 1.)
                self.assertLess(baseline[0]["pointMeanErrorCm"], 1e-3)
                self.assertLess(baseline[0]["depthAbsoluteRelativeError"], 1e-5)
                package = exportResultPackage(part, output)
                self.assertEqual(package["packagedCaseCount"], 10)
                self.assertTrue(package["verified"])
                # A smaller/new selection must not silently compare against missing raw VGGT data.
                (vggt / "cases/A001_set_00/anchor_prediction.npz").unlink()
                failed = evaluate_part(self.dataset, output, 1, "Connor", vggt_part_root=vggt)
                self.assertFalse(failed["complete"])
                self.assertEqual(len(failed["failures"]), 1)
                self.assertIn("raw prediction missing", failed["failures"][0]["error"])
                self.assertFalse(read_json(part / "report/completion.json")["complete"])
                self.assertEqual(read_json(part / "comparison/report/completion.json")["matchedSuccessfulCaseCount"], 9)
                with self.assertRaisesRegex(ValueError, "failed scores"):
                    exportResultPackage(part, output)
                # Prevent comparing rows with different GT evaluation regions.
                path = part / "comparison/vggt/cases/A001_set_01/metrics.json"
                record = read_json(path)
                record["identity"]["targetIdentity"] = "different-region"
                write_json(path, record)
                with self.assertRaisesRegex(ValueError, "identical inputs/targets"):
                    write_reports(part, include_vggt=True)
            finally:
                (self.model_dir / "temporarily_hidden").rename(self.model_dir / "model.safetensors")

    def testInvalidPredictionsInsideCropReduceCoverage(self):
        from Helpers.vggt_anchor_reconstruction_evaluator import VggtAnchorReconstructionEvaluator as Scorer
        target = common_target(self.dataset.readAnchorTarget("A001"))
        prediction = plane_prediction()
        prediction["depth"][100, 100] = np.nan
        row = Scorer.scoreAnchorPrediction(restore_original_grid(prediction), target)[0]
        self.assertEqual(row["status"], "partial_predictions")
        self.assertLess(row["coverage"], 1.)
        self.assertIsNone(row["pointMeanErrorCm"])


@unittest.skipUnless(os.environ.get("DUST3R_SOURCE"), "Set DUST3R_SOURCE to test the real upstream loader/optimizer")
class OfficialUpstreamTest(unittest.TestCase):
    def testLoaderGeometryAndRealGlobalOptimizer(self):
        import sys
        sys.path.insert(0, os.environ["DUST3R_SOURCE"])
        import torch
        from PIL import Image
        from dust3r.utils.image import load_images, _resize_pil_image
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
        from dust3r.image_pairs import make_pairs
        from Dust3r_baseline.run import PAIR_GRAPH
        pairs = make_pairs([{"idx": i} for i in range(10)], scene_graph=PAIR_GRAPH, symmetrize=True)
        self.assertEqual(len(pairs), 18)
        self.assertEqual({(a["idx"], b["idx"]) for a, b in pairs},
                         {(0, i) for i in range(1, 10)} | {(i, 0) for i in range(1, 10)})
        with tempfile.TemporaryDirectory() as temporary:
            # Coordinate-colored image verifies actual upstream crop and resize dimensions.
            image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (392, 518, 3), dtype=np.uint8))
            path = Path(temporary) / "anchor.png"
            image.save(path)
            loaded = load_images([str(path)], size=512, verbose=False)[0]
            expected = np.asarray(_resize_pil_image(image, 512).crop((0, 1, 512, 385)))
            actual = loaded["img"][0].permute(1, 2, 0).numpy()
            np.testing.assert_allclose(actual, expected / 127.5 - 1, atol=1e-7)
        # Real optimizer on tiny synthetic pair predictions; no weights/model mocks.
        height, width, focal = 16, 16, 12.
        y, x = np.indices((height, width))
        points = np.stack(((x-width/2)*2/focal, (y-height/2)*2/focal, np.full_like(x, 2.)), axis=-1)
        images = [{"idx": i, "img": torch.zeros(1, 3, height, width), "true_shape": np.array([[height, width]]),
                   "instance": str(i)} for i in range(3)]
        pairs = make_pairs(images, scene_graph=PAIR_GRAPH, symmetrize=True)
        # Exercise the real network/inference API with a tiny random model, not downloaded weights.
        from dust3r.model import AsymmetricCroCo3DStereo
        from dust3r.inference import inference
        tiny_model = AsymmetricCroCo3DStereo(img_size=(16, 16), patch_size=16, enc_embed_dim=32,
                                           enc_depth=1, enc_num_heads=4, dec_embed_dim=32,
                                           dec_depth=1, dec_num_heads=4, head_type="linear", pos_embed="RoPE100").eval()
        network_output = inference(pairs, tiny_model, "cpu", batch_size=1, verbose=False)
        self.assertEqual(tuple(network_output["pred1"]["pts3d"].shape), (len(pairs), height, width, 3))
        self.assertFalse(network_output["pred1"]["pts3d"].requires_grad)
        first, second, p1, p2 = [], [], [], []
        for a, b in pairs:
            first.append(a["idx"])
            second.append(b["idx"])
            p1.append(points)
            other = points.copy()
            other[..., 0] += (b["idx"] - a["idx"]) * .1
            p2.append(other)
        output = {"view1": {"idx": first}, "view2": {"idx": second},
                  "pred1": {"pts3d": torch.tensor(np.array(p1), dtype=torch.float32), "conf": torch.full((len(pairs),height,width), 3.)},
                  "pred2": {"pts3d_in_other_view": torch.tensor(np.array(p2), dtype=torch.float32), "conf": torch.full((len(pairs),height,width), 3.)}}
        scene = global_aligner(output, device="cpu", mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
        loss = scene.compute_global_alignment(init="mst", niter=3, schedule="cosine", lr=.01)
        self.assertTrue(np.isfinite(float(loss)))
        self.assertEqual(tuple(scene.get_depthmaps()[0].shape), (height, width))
        self.assertEqual(tuple(scene.get_pts3d()[0].shape), (height, width, 3))
        self.assertEqual(tuple(scene.get_intrinsics().shape), (3, 3, 3))


if __name__ == "__main__":
    unittest.main()
