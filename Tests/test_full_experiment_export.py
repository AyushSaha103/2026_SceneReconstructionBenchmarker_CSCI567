"""Verify persistent ZIP contents and prevent an incomplete run masquerading as full."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from export_vggt_full_experiment import exportResultPackage


class ResultPackageTest(unittest.TestCase):
    def testUniqueVerifiedExportAndIncompleteRejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            part = root / "part_1_of_4"
            case = part / "cases/A001_set_00"
            case.mkdir(parents=True)
            (case / "metrics.json").write_text("{}")
            (case / "prediction_receipt.json").write_text("{}")
            (case / "anchor_prediction.npz").write_bytes(b"raw prediction")
            (case / "metrics.json.partial").write_text("unfinished")
            manifest = {"part": 1, "caseIds": ["A001_set_00", "A001_set_01"]}
            (part / "run_manifest.json").write_text(json.dumps(manifest))
            (part / "report").mkdir()
            report = {"availableCaseCount": 1, "failedMetricRows": 0}
            (part / "report/completion.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "finish CPU evaluation"):
                exportResultPackage(part, root)
            pilot = exportResultPackage(part, root, allowIncompletePart=True)
            self.assertIn("_pilot_", pilot["package"])
            manifest["caseIds"] = ["A001_set_00"]
            (part / "run_manifest.json").write_text(json.dumps(manifest))
            first = exportResultPackage(part, root)
            second = exportResultPackage(part, root)
            self.assertNotEqual(first["package"], second["package"])
            self.assertEqual(first["packagedCaseCount"], 1)
            self.assertTrue(first["verified"])
            with zipfile.ZipFile(first["package"]) as archive:
                self.assertIn("part_1_of_4/cases/A001_set_00/metrics.json", archive.namelist())
                self.assertFalse(any(name.endswith((".npz", ".partial")) for name in archive.namelist()))
            def corruptCopy(source, destination):
                Path(destination).write_bytes(b"interrupted copy")
            with patch("export_vggt_full_experiment.shutil.copyfile", side_effect=corruptCopy):
                with self.assertRaisesRegex(IOError, "checksum"):
                    exportResultPackage(part, root)
            self.assertEqual(len(list(root.glob("*.zip"))), 3)


if __name__ == "__main__":
    unittest.main()
