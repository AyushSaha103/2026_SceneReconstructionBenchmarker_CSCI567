"""Run COLMAP-native cases in a process separate from PyTorch's OpenMP runtime.

The macOS wheels bundle distinct libomp copies; importing both libraries into
one process aborts. Production conversion and sampling are separate drivers.
This sequential subprocess preserves that same boundary during test discovery
instead of enabling the unsafe KMP_DUPLICATE_LIB_OK workaround.
"""

from pathlib import Path
import subprocess
import sys
import unittest


class Eth3dConversionProcessTests(unittest.TestCase):
    def testColmapConversionCasesInSeparateProcess(self):
        completed = subprocess.run(
            [sys.executable, "-m", "unittest", "Tests.eth3d_conversion_cases", "-v"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
