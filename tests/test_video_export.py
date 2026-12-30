"""Check complete H.264 export, metadata and invalid input without model weights."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from pipeline import process_video


class FakeDetector:
    def __init__(self, **settings):
        self.visible_lanes = [object(), object()]

    def process(self, frame, debug=False):
        out = frame.copy()
        out[:, :10] = (0, 106, 255)
        return out


class VideoExportTests(unittest.TestCase):
    @patch("pipeline.LaneDetector", FakeDetector)
    def test_all_frames_export_at_original_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.avi"
            destination = Path(directory) / "output.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12, (160, 90))
            for value in range(12):
                writer.write(np.full((90, 160, 3), value * 10, np.uint8))
            writer.release()
            report = process_video(source, destination, {}, max_width=120)
            self.assertEqual(report["frames_processed"], 12)
            self.assertEqual(report["both_boundaries_visible_fraction"], 1)
            self.assertEqual(report["duration_seconds"], 1)
            output = cv2.VideoCapture(str(destination))
            try:
                self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_COUNT)), 12)
                self.assertAlmostEqual(output.get(cv2.CAP_PROP_FPS), 12)
                self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_WIDTH)), 120)
                self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_HEIGHT)), 66)
                decoded = 0
                while output.read()[0]:
                    decoded += 1
                self.assertEqual(decoded, 12)
            finally:
                output.release()

    def test_unreadable_input_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Cannot open video"):
                process_video(Path(directory) / "missing.mp4", Path(directory) / "out.mp4", {})


if __name__ == "__main__":
    unittest.main()
