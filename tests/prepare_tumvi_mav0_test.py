"""Check 16-bit TUM VI inputs, independent monocular indexing and mocap gaps."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_tumvi_mav0 import prepare


class TumViInputTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.source = Path(root.name) / "mav0"
        self.output = Path(root.name) / "adapter"
        self.t = 1520530308199447626
        self.camera("cam0")
        imu = self.source / "imu0"
        imu.mkdir()
        (imu / "data.csv").write_text(
            f"{self.t - 1},0,0,0,0,0,9.81\n{self.t + 1},0,0,0,0,0,9.81\n")

    def camera(self, name, dt=0):
        t = self.t + dt
        camera = self.source / name
        (camera / "data").mkdir(parents=True)
        self.assertTrue(cv2.imwrite(str(camera / f"data/{t}.png"),
                                    np.zeros((512, 512), np.uint16)))
        (camera / "data.csv").write_text(f"#timestamp [ns],filename\n{t},{t}.png\n")

    def test_monocular(self):
        self.camera("cam1", 1)
        dso = self.source.parent / "dso/cam0"
        dso.mkdir(parents=True)
        (dso / "pcalib.txt").write_text(" ".join(str(i) for i in range(256)))
        (dso / "times.txt").write_text(f"# duration (ms)\n{self.t} 1520530308.199447626 1.462315\n")
        self.assertEqual(prepare(self.source, self.output, monocular=True), (1, 2, 0))
        self.assertFalse((self.output / "cam1").exists())
        self.assertFalse((self.source / "cam0/sensor.yaml").exists())
        self.assertTrue((self.output / "cam0/data").samefile(self.source / "cam0/data"))
        self.assertEqual((self.output / "cam0/exposure.csv").read_text().splitlines()[-1],
                         f"{self.t},1462315")
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output, monocular=True)

    def test_stereo_and_truth(self):
        self.camera("cam1")
        mocap = self.source / "mocap0"
        mocap.mkdir()
        times = [self.t - 25_000_000, self.t, self.t + 25_000_001, self.t + 33_333_334]
        (mocap / "data.csv").write_text("".join(f"{t},0,0,0,1,0,0,0\n" for t in times))
        self.assertEqual(prepare(self.source, self.output), (1, 2, 2))
        ref = self.output / "state_groundtruth_estimate0"
        self.assertEqual((ref / "coverage.csv").read_text().splitlines(),
                         ["start_ns,end_ns", f"{times[0]},{times[1]}", f"{times[2]},{times[3]}"])
        self.assertTrue((ref / "data.csv").samefile(mocap / "data.csv"))
        self.assertIn("equidistant", (self.output / "cam1/sensor.yaml").read_text())

    def test_mismatched_indexes(self):
        self.camera("cam1", 1)
        with self.assertRaisesRegex(ValueError, "synchronized"):
            prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_wrong_sensor(self):
        camera = self.source / "cam0"
        cv2.imwrite(str(camera / f"data/{self.t}.png"), np.zeros((512, 512), np.uint8))
        with self.assertRaisesRegex(ValueError, "512_16"):
            prepare(self.source, self.output, monocular=True)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
