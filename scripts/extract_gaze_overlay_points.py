#!/usr/bin/env python3
"""Extract projected gaze points from an RGB+gaze overlay video."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


class GazeMarker(NamedTuple):
    x: float
    y: float
    area: int


def detect_gaze_marker(
    raw_frame: np.ndarray,
    overlay_frame: np.ndarray,
    *,
    min_diff: int = 35,
    red_min: int = 160,
    min_area: int = 10,
    max_area: int = 500,
    red_ratio: float = 1.5,
) -> GazeMarker | None:
    if raw_frame.shape != overlay_frame.shape:
        raise ValueError("raw and overlay frames must have the same shape")

    diff = cv2.absdiff(overlay_frame, raw_frame)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blue = overlay_frame[:, :, 0].astype(np.float32)
    green = overlay_frame[:, :, 1].astype(np.float32)
    red = overlay_frame[:, :, 2].astype(np.float32)
    mask = (
        (diff_gray >= min_diff)
        & (red >= red_min)
        & (red >= green * red_ratio)
        & (red >= blue * red_ratio)
    ).astype(np.uint8)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    candidates: list[tuple[float, int, float, float]] = []
    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if not min_area <= area <= max_area:
            continue
        component_mask = labels == component_id
        score = float(area * diff_gray[component_mask].mean())
        x, y = centroids[component_id]
        candidates.append((score, area, float(x), float(y)))

    if not candidates:
        return None
    _, area, x, y = max(candidates, key=lambda item: item[0])
    return GazeMarker(x=x, y=y, area=area)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_rgb_video", type=Path)
    parser.add_argument("rgb_gaze_video", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--min-diff", type=int, default=35)
    parser.add_argument("--red-min", type=int, default=160)
    parser.add_argument("--min-area", type=int, default=10)
    parser.add_argument("--max-area", type=int, default=500)
    return parser.parse_args(argv)


def frame_bounds(capture: cv2.VideoCapture, args: argparse.Namespace) -> tuple[int, int, float]:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        raise RuntimeError("Could not determine video FPS")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = args.start_frame if args.start_frame is not None else 0
    end_frame = args.end_frame if args.end_frame is not None else frame_count - 1
    if args.start is not None:
        start_frame = round(args.start * fps)
    if args.end is not None:
        end_frame = round(args.end * fps)
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("invalid frame range")
    return start_frame, min(end_frame, frame_count - 1), fps


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raw_capture = cv2.VideoCapture(str(args.raw_rgb_video))
    overlay_capture = cv2.VideoCapture(str(args.rgb_gaze_video))
    if not raw_capture.isOpened():
        raise RuntimeError(f"Could not open {args.raw_rgb_video}")
    if not overlay_capture.isOpened():
        raise RuntimeError(f"Could not open {args.rgb_gaze_video}")

    raw_width = int(raw_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = int(raw_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    overlay_width = int(overlay_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    overlay_height = int(overlay_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (raw_width, raw_height) != (overlay_width, overlay_height):
        raise ValueError("raw and RGB+gaze videos must have the same dimensions")

    start_frame, end_frame, fps = frame_bounds(raw_capture, args)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    raw_capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    overlay_capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    with args.output_csv.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["source_frame", "source_time_s", "gaze_x", "gaze_y", "visible", "marker_area"])
        for frame_index in range(start_frame, end_frame + 1):
            ok_raw, raw_frame = raw_capture.read()
            ok_overlay, overlay_frame = overlay_capture.read()
            if not ok_raw or not ok_overlay:
                break
            marker = detect_gaze_marker(
                raw_frame,
                overlay_frame,
                min_diff=args.min_diff,
                red_min=args.red_min,
                min_area=args.min_area,
                max_area=args.max_area,
            )
            source_time_s = frame_index / fps
            if marker is None:
                writer.writerow([frame_index, f"{source_time_s:.3f}", "", "", 0, ""])
            else:
                writer.writerow([
                    frame_index,
                    f"{source_time_s:.3f}",
                    f"{marker.x:.2f}",
                    f"{marker.y:.2f}",
                    1,
                    marker.area,
                ])

    raw_capture.release()
    overlay_capture.release()
    print(f"Wrote {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
