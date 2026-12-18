"""Exercise the bundled CPU demo without local experiment data."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


DEMO = Path(__file__).resolve().parents[1] / "demo"


class DemoTest(unittest.TestCase):
    def test_recreate_inputs(self):
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable, str(DEMO / "generate_example.py"), "--output", work],
                           cwd=work, check=True)
            source = DEMO / "example_data"
            pd.testing.assert_frame_equal(pd.read_csv(source / "concepts.csv"),
                                          pd.read_csv(Path(work) / "concepts.csv"))
            for name in ("activations.npy", "relevance.npy"):
                np.testing.assert_allclose(np.load(source / name), np.load(Path(work) / name),
                                           rtol=1e-6, atol=1e-6)

    def test_run_from_another_directory(self):
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable, str(DEMO / "run_demo.py"), "--check", "--output", work],
                           cwd=work, check=True)
            self.assertTrue((Path(work) / "explanation.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
