from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class GazeAoiIntersectionsTest(unittest.TestCase):
    def test_assigns_ooi_and_summary_from_projected_gaze_points(self):
        module = load_script("gaze_aoi_intersections")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            boxes_csv = tmp_path / "boxes.csv"
            gaze_csv = tmp_path / "gaze.csv"
            frame_csv = tmp_path / "frames.csv"
            object_csv = tmp_path / "objects.csv"
            summary_json = tmp_path / "summary.json"

            with boxes_csv.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["source_frame", "source_time_s", "step_time_s", "object", "label", "visible", "x", "y", "width", "height"])
                for frame, time_s in [(10, 1.0), (11, 1.1), (12, 1.2)]:
                    writer.writerow([frame, time_s, time_s - 1.0, "salt", "SALT", 1, 0, 0, 10, 10])
                    writer.writerow([frame, time_s, time_s - 1.0, "sugar", "SUGAR", 1, 20, 0, 10, 10])

            with gaze_csv.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["source_frame", "gaze_x", "gaze_y"])
                writer.writerow([10, 5, 5])
                writer.writerow([11, 25, 5])
                writer.writerow([12, 15, 15])

            module.main([
                str(boxes_csv),
                str(gaze_csv),
                "--frame-csv",
                str(frame_csv),
                "--object-csv",
                str(object_csv),
                "--summary-json",
                str(summary_json),
                "--fps",
                "10",
            ])

            with frame_csv.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["current_ooi"] for row in rows], ["salt", "sugar", "none"])
            self.assertEqual([row["hit_objects"] for row in rows], ["salt", "sugar", ""])

            with object_csv.open() as f:
                object_rows = list(csv.DictReader(f))
            hits = {(row["source_frame"], row["object"]): row["gaze_in_box"] for row in object_rows}
            self.assertEqual(hits[("10", "salt")], "1")
            self.assertEqual(hits[("10", "sugar")], "0")
            self.assertEqual(hits[("11", "salt")], "0")
            self.assertEqual(hits[("11", "sugar")], "1")

            summary = json.loads(summary_json.read_text())
            self.assertEqual(summary["object_switch_count"], 1)
            self.assertEqual(summary["state_switch_count"], 2)
            self.assertAlmostEqual(summary["object_dwell_time_s"]["salt"], 0.1)
            self.assertAlmostEqual(summary["object_dwell_time_s"]["sugar"], 0.1)
            self.assertAlmostEqual(summary["dwell_time_s"]["none"], 0.1)


class ExtractGazeOverlayPointsTest(unittest.TestCase):
    def test_detects_red_overlay_marker_from_raw_overlay_difference(self):
        module = load_script("extract_gaze_overlay_points")
        raw = np.zeros((40, 40, 3), dtype=np.uint8)
        overlay = raw.copy()
        overlay[8:13, 18:23, 2] = 255
        overlay[0, 0] = [20, 20, 20]

        point = module.detect_gaze_marker(raw, overlay)

        self.assertIsNotNone(point)
        assert point is not None
        self.assertAlmostEqual(point.x, 20.0, delta=0.1)
        self.assertAlmostEqual(point.y, 10.0, delta=0.1)
        self.assertEqual(point.area, 25)


if __name__ == "__main__":
    unittest.main()
