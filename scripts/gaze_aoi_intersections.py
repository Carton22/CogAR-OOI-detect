#!/usr/bin/env python3
"""Intersect frame-aligned gaze points with tracked object AOI boxes."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple


GAZE_X_COLUMNS = ("gaze_x", "gaze_x_px", "x", "x_px", "rgb_x", "projected_x", "projected_x_px")
GAZE_Y_COLUMNS = ("gaze_y", "gaze_y_px", "y", "y_px", "rgb_y", "projected_y", "projected_y_px")
FRAME_COLUMNS = ("source_frame", "frame", "frame_index", "rgb_frame")
TIME_COLUMNS = ("source_time_s", "timestamp_s", "time_s", "video_time_s", "rgb_time_s")


class BoxRow(NamedTuple):
    source_frame: int
    source_time_s: float
    step_time_s: float
    key: str
    label: str
    visible: bool
    x: float
    y: float
    width: float
    height: float


class GazePoint(NamedTuple):
    x: float | None
    y: float | None
    valid: bool
    source_frame: int | None
    source_time_s: float | None


def optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(round(float(value)))


def choose_column(fieldnames: list[str] | None, candidates: tuple[str, ...]) -> str | None:
    if not fieldnames:
        return None
    lowered = {name.lower(): name for name in fieldnames}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "none", "nan"}


def point_in_box(x: float | None, y: float | None, box: BoxRow, margin: float = 0.0) -> bool:
    if x is None or y is None:
        return False
    return (
        box.x - margin <= x <= box.x + box.width + margin
        and box.y - margin <= y <= box.y + box.height + margin
    )


def box_center_distance_sq(x: float, y: float, box: BoxRow) -> float:
    center_x = box.x + box.width / 2.0
    center_y = box.y + box.height / 2.0
    return (x - center_x) ** 2 + (y - center_y) ** 2


def select_ooi(gaze: GazePoint, boxes: list[BoxRow], margin: float = 0.0) -> tuple[str, list[str]]:
    if not gaze.valid or gaze.x is None or gaze.y is None:
        return "unknown", []
    hits = [box for box in boxes if box.visible and point_in_box(gaze.x, gaze.y, box, margin)]
    if not hits:
        return "none", []
    selected = min(hits, key=lambda box: box_center_distance_sq(gaze.x or 0.0, gaze.y or 0.0, box))
    return selected.key, [box.key for box in hits]


def load_boxes(path: Path) -> dict[int, list[BoxRow]]:
    frames: dict[int, list[BoxRow]] = defaultdict(list)
    with path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            box = BoxRow(
                source_frame=int(row["source_frame"]),
                source_time_s=float(row["source_time_s"]),
                step_time_s=float(row["step_time_s"]),
                key=row["object"],
                label=row.get("label") or row["object"],
                visible=truthy(row.get("visible")),
                x=float(row["x"]),
                y=float(row["y"]),
                width=float(row["width"]),
                height=float(row["height"]),
            )
            frames[box.source_frame].append(box)
    if not frames:
        raise ValueError(f"{path} contains no box rows")
    return dict(sorted(frames.items()))


def load_gaze(
    path: Path,
    *,
    gaze_time_zero_us: float | None = None,
) -> tuple[dict[int, GazePoint], list[GazePoint]]:
    by_frame: dict[int, GazePoint] = {}
    by_time: list[GazePoint] = []
    with path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = reader.fieldnames
        x_col = choose_column(fieldnames, GAZE_X_COLUMNS)
        y_col = choose_column(fieldnames, GAZE_Y_COLUMNS)
        frame_col = choose_column(fieldnames, FRAME_COLUMNS)
        time_col = choose_column(fieldnames, TIME_COLUMNS)
        has_mps_timestamp = bool(fieldnames and "tracking_timestamp_us" in fieldnames)
        if not x_col or not y_col:
            if fieldnames and {"left_yaw_rads_cpf", "right_yaw_rads_cpf", "pitch_rads_cpf"} <= set(fieldnames):
                raise ValueError(
                    "MPS eye-gaze yaw/pitch must be projected to RGB pixel coordinates before AOI intersection. "
                    "Use a projected gaze CSV, or extract projected points from an RGB+gaze overlay video."
                )
            raise ValueError("gaze CSV must contain projected x/y columns")

        rows = list(reader)
        if has_mps_timestamp and gaze_time_zero_us is None and rows:
            first_timestamp = optional_float(rows[0].get("tracking_timestamp_us"))
            gaze_time_zero_us = first_timestamp

        for row in rows:
            x = optional_float(row.get(x_col))
            y = optional_float(row.get(y_col))
            frame = optional_int(row.get(frame_col)) if frame_col else None
            time_s = optional_float(row.get(time_col)) if time_col else None
            if time_s is None and has_mps_timestamp and gaze_time_zero_us is not None:
                timestamp_us = optional_float(row.get("tracking_timestamp_us"))
                if timestamp_us is not None:
                    time_s = (timestamp_us - gaze_time_zero_us) / 1_000_000.0
            point = GazePoint(x=x, y=y, valid=x is not None and y is not None, source_frame=frame, source_time_s=time_s)
            if frame is not None:
                by_frame[frame] = point
            if time_s is not None:
                by_time.append(point)

    by_time.sort(key=lambda point: point.source_time_s if point.source_time_s is not None else -math.inf)
    if not by_frame and not by_time:
        raise ValueError(f"{path} contains no usable gaze rows")
    return by_frame, by_time


def nearest_gaze(
    source_frame: int,
    source_time_s: float,
    by_frame: dict[int, GazePoint],
    by_time: list[GazePoint],
    max_time_gap_s: float,
) -> GazePoint:
    if source_frame in by_frame:
        return by_frame[source_frame]
    if not by_time:
        return GazePoint(None, None, False, None, None)
    times = [point.source_time_s for point in by_time]
    index = bisect.bisect_left(times, source_time_s)
    candidates = []
    for candidate_index in (index - 1, index):
        if 0 <= candidate_index < len(by_time):
            point = by_time[candidate_index]
            if point.source_time_s is not None:
                candidates.append((abs(point.source_time_s - source_time_s), point))
    if not candidates:
        return GazePoint(None, None, False, None, None)
    distance, point = min(candidates, key=lambda item: item[0])
    if distance > max_time_gap_s:
        return GazePoint(None, None, False, None, None)
    return point


def infer_frame_duration(frames: dict[int, list[BoxRow]], fps: float | None, frame_duration_s: float | None) -> float:
    if frame_duration_s is not None:
        return frame_duration_s
    if fps is not None:
        return 1.0 / fps
    times = [boxes[0].source_time_s for _, boxes in sorted(frames.items()) if boxes]
    diffs = [right - left for left, right in zip(times, times[1:]) if right > left]
    if not diffs:
        return 0.0
    return statistics.median(diffs)


def summarize(frame_rows: list[dict[str, str]], object_keys: list[str], frame_duration_s: float) -> dict[str, object]:
    dwell = Counter()
    object_hits = Counter()
    states: list[str] = []
    object_key_set = set(object_keys)
    for row in frame_rows:
        state = row["current_ooi"]
        states.append(state)
        dwell[state] += frame_duration_s
        if state in object_key_set:
            object_hits[state] += 1

    object_sequence = [state for state in states if state in object_key_set]
    collapsed_object_sequence = [
        state for index, state in enumerate(object_sequence) if index == 0 or state != object_sequence[index - 1]
    ]
    collapsed_state_sequence = [
        state for index, state in enumerate(states) if index == 0 or state != states[index - 1]
    ]
    return {
        "frame_count": len(frame_rows),
        "frame_duration_s": frame_duration_s,
        "valid_gaze_frame_count": sum(1 for row in frame_rows if row["gaze_valid"] == "1"),
        "object_switch_count": max(0, len(collapsed_object_sequence) - 1),
        "state_switch_count": max(0, len(collapsed_state_sequence) - 1),
        "dwell_time_s": {key: round(value, 6) for key, value in sorted(dwell.items())},
        "object_dwell_time_s": {key: round(dwell.get(key, 0.0), 6) for key in object_keys},
        "object_hit_frame_count": {key: object_hits.get(key, 0) for key in object_keys},
    }


def format_number(value: float | None, digits: int = 3) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("boxes_csv", type=Path)
    parser.add_argument("gaze_csv", type=Path)
    parser.add_argument("--frame-csv", type=Path, required=True)
    parser.add_argument("--object-csv", type=Path)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--frame-duration-s", type=float)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--max-gaze-time-gap-s", type=float, default=0.1)
    parser.add_argument("--gaze-time-zero-us", type=float)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    frames = load_boxes(args.boxes_csv)
    by_frame, by_time = load_gaze(args.gaze_csv, gaze_time_zero_us=args.gaze_time_zero_us)
    frame_duration_s = infer_frame_duration(frames, args.fps, args.frame_duration_s)
    object_keys = sorted({box.key for boxes in frames.values() for box in boxes})

    args.frame_csv.parent.mkdir(parents=True, exist_ok=True)
    if args.object_csv:
        args.object_csv.parent.mkdir(parents=True, exist_ok=True)
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    frame_rows: list[dict[str, str]] = []
    object_rows: list[dict[str, str]] = []
    for source_frame, boxes in frames.items():
        source_time_s = boxes[0].source_time_s
        step_time_s = boxes[0].step_time_s
        gaze = nearest_gaze(source_frame, source_time_s, by_frame, by_time, args.max_gaze_time_gap_s)
        current_ooi, hit_objects = select_ooi(gaze, boxes, args.margin)
        frame_rows.append({
            "source_frame": str(source_frame),
            "source_time_s": format_number(source_time_s),
            "step_time_s": format_number(step_time_s),
            "gaze_x": format_number(gaze.x, 2),
            "gaze_y": format_number(gaze.y, 2),
            "gaze_valid": "1" if gaze.valid else "0",
            "current_ooi": current_ooi,
            "hit_object_count": str(len(hit_objects)),
            "hit_objects": "|".join(hit_objects),
        })
        for box in boxes:
            object_rows.append({
                "source_frame": str(box.source_frame),
                "source_time_s": format_number(box.source_time_s),
                "step_time_s": format_number(box.step_time_s),
                "object": box.key,
                "label": box.label,
                "visible": "1" if box.visible else "0",
                "x": str(int(round(box.x))),
                "y": str(int(round(box.y))),
                "width": str(int(round(box.width))),
                "height": str(int(round(box.height))),
                "gaze_x": format_number(gaze.x, 2),
                "gaze_y": format_number(gaze.y, 2),
                "gaze_valid": "1" if gaze.valid else "0",
                "gaze_in_box": "1" if point_in_box(gaze.x, gaze.y, box, args.margin) and box.visible else "0",
                "current_ooi": current_ooi,
            })

    with args.frame_csv.open("w", newline="") as csv_file:
        fieldnames = ["source_frame", "source_time_s", "step_time_s", "gaze_x", "gaze_y", "gaze_valid", "current_ooi", "hit_object_count", "hit_objects"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(frame_rows)

    if args.object_csv:
        with args.object_csv.open("w", newline="") as csv_file:
            fieldnames = ["source_frame", "source_time_s", "step_time_s", "object", "label", "visible", "x", "y", "width", "height", "gaze_x", "gaze_y", "gaze_valid", "gaze_in_box", "current_ooi"]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(object_rows)

    summary = summarize(frame_rows, object_keys, frame_duration_s)
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Wrote {args.frame_csv}")
    if args.object_csv:
        print(f"Wrote {args.object_csv}")
    if args.summary_json:
        print(f"Wrote {args.summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
