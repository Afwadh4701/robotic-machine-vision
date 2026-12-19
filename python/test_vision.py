"""Offline checks. Run from the repository root using unittest discovery."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import zipfile
from collections import Counter

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")

from pet_breeds import make_histogram
import make_example, reconstruct
import track


class Tracking(unittest.TestCase):
    def test_gap_and_constant_velocity(self):
        points = np.array(
            [[np.nan, np.nan], [1.0, 2.0], [2.0, 4.0], [np.nan, np.nan], [4.0, 8.0]]
        )
        out = track.smooth(points)
        self.assertTrue(np.isnan(out[0]).all())
        self.assertTrue(np.isfinite(out[1:]).all())
        self.assertGreater(out[3, 0], out[2, 0])
        self.assertEqual(track.jitter(np.array([[1, 2], [2, 4], [3, 6]])), 0)
        self.assertTrue(np.isnan(track.jitter(points[:2])))

    def test_red_detection_and_absence(self):
        image = np.zeros((180, 320, 3), np.uint8)
        self.assertTrue(np.isnan(track.locate(image)).all())
        image[70:101, 150:171] = [0, 0, 220]
        np.testing.assert_allclose(track.locate(image), [161, 86], atol=0.1)

    def test_recorded_move(self):
        time, raw, filtered = track.replay(track.CLIP)
        self.assertEqual(len(time), 120)
        self.assertTrue(np.all(np.diff(time) > 0))
        self.assertTrue(np.all(np.isfinite(raw)))
        self.assertLess(track.jitter(filtered), track.jitter(raw))
        self.assertGreater(raw[-1, 0] - raw[0, 0], 40)
        self.assertLess(raw[:, 1].min(), 70)

    def test_crops(self):
        with zipfile.ZipFile(track.CLIP.parent / "matlab" / "tabletop-inputs.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(
                Counter(
                    Path(n).parent.name
                    for n in z.namelist()
                    if n.startswith("object_dataset/")
                ),
                {"red_cup": 120, "blue_object": 84},
            )
            for name in z.namelist():
                if not name.startswith("object_dataset/"):
                    continue
                crop = cv2.imdecode(
                    np.frombuffer(z.read(name), dtype=np.uint8), cv2.IMREAD_COLOR
                )
                self.assertEqual(crop.shape, (64, 64, 3))


class Learning(unittest.TestCase):
    def test_histogram(self):
        class Vocabulary:
            def predict(self, data):
                return np.array([1, 2, 2, 1, 1])

        self.assertEqual(make_histogram(None, None, 3).sum(), 0)
        np.testing.assert_allclose(
            make_histogram(np.ones((5, 32)), Vocabulary(), 3), [0, 0.6, 0.4]
        )


class Stereo(unittest.TestCase):
    def test_scene_and_reconstruction(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            make_example.generate(root / "pair")
            with np.load(root / "pair" / "some_corresp.npz") as z:
                diff = z["pts1"] - z["pts2"]
                self.assertEqual(set(diff[:, 0]), {8, 20, 40})
                self.assertTrue((diff[:, 1] == 0).all())
            error = reconstruct.run(root / "pair", root / "plots")
            self.assertLess(error, 1e-6)
            self.assertEqual(len(list((root / "plots").glob("*.png"))), 6)
            with self.assertRaises(FileExistsError):
                make_example.generate(root / "pair")


if __name__ == "__main__":
    unittest.main()
