"""Importing one helper must not load every other helper's dependencies (Colab has no ultralytics)."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]


def runPythonInRepository(pythonCode: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", pythonCode], cwd=REPOSITORY_DIRECTORY, capture_output=True, text=True, check=True
    ).stdout.strip()


class HelpersPackageTest(unittest.TestCase):
    def testVggtHelpersDoNotLoadTheYoloDependency(self) -> None:
        loadedUltralytics = runPythonInRepository(
            "import sys\n"
            "import Helpers.vggt_frame_batch_inference_runner, Helpers.vggt_reconstruction_evaluator\n"
            "print('ultralytics' in sys.modules)"
        )
        self.assertEqual(loadedUltralytics, "False")

    def testPackageLevelImportsStillWork(self) -> None:
        importedName = runPythonInRepository(
            "from Helpers import ConcatenatedVideoFrameViewer, PointCloudAndCameraTrajectoryViewer\n"
            "print(PointCloudAndCameraTrajectoryViewer.__name__)"
        )
        self.assertEqual(importedName, "PointCloudAndCameraTrajectoryViewer")

    @unittest.skipUnless(importlib.util.find_spec("ultralytics"), "the YOLO helper needs ultralytics")
    def testYoloDriverImportStillWorks(self) -> None:
        importedName = runPythonInRepository("from Helpers import YoloDepthPointCloudReconstructor\nprint(YoloDepthPointCloudReconstructor.__name__)")
        self.assertEqual(importedName, "YoloDepthPointCloudReconstructor")


if __name__ == "__main__":
    unittest.main()
