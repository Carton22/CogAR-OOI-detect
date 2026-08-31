#!/usr/bin/env python3
"""Track configured object AOIs with bidirectional CSRT and render an MP4/CSV."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Target:
    key: str
    label: str
    color_bgr: tuple[int, int, int]
    keyframes: list[tuple[float, tuple[int, int, int, int]]]


def load_targets(path: Path, duration: float) -> list[Target]:
    data = json.loads(path.read_text())
    targets = []
    seen = set()
    for item in data.get("objects", []):
        key = str(item["key"])
        if key in seen:
            raise ValueError(f"Duplicate object key: {key}")
        seen.add(key)
        color = tuple(int(v) for v in item.get("color_bgr", [0, 255, 0]))
        if len(color) != 3 or any(v < 0 or v > 255 for v in color):
            raise ValueError(f"Invalid color_bgr for {key}")
        keyframes = [
            (float(entry["time_s"]), tuple(int(v) for v in entry["bbox"]))
            for entry in item["keyframes"]
        ]
        if len(keyframes) < 2 or any(len(box) != 4 or min(box[2:]) <= 0 for _, box in keyframes):
            raise ValueError(f"{key} needs at least two valid keyframes")
        times = [time_s for time_s, _ in keyframes]
        if times != sorted(times) or len(times) != len(set(times)):
            raise ValueError(f"{key} keyframe times must be strictly increasing")
        if times[0] > 0 or times[-1] + 1e-6 < duration:
            raise ValueError(f"{key} keyframes must cover 0 through {duration:.3f}s")
        targets.append(Target(key, str(item.get("label", key)), color, keyframes))
    if not targets:
        raise ValueError("Configuration contains no objects")
    return targets


def create_tracker():
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    raise RuntimeError("This OpenCV build does not provide CSRT tracking")


def scaled_box(box, scale: float):
    return tuple(float(value) * scale for value in box)


def track_direction(frames, initial_box, reverse=False):
    ordered = list(reversed(frames)) if reverse else frames
    tracker = create_tracker()
    tracker.init(ordered[0], initial_box)
    tracked = [tuple(float(v) for v in initial_box)]
    previous = tracked[0]
    for frame in ordered[1:]:
        ok, candidate = tracker.update(frame)
        if ok:
            previous = tuple(float(v) for v in candidate)
        tracked.append(previous)
    if reverse:
        tracked.reverse()
    return tracked


def interpolate(keyframes, time_s):
    if time_s <= keyframes[0][0]:
        return keyframes[0][1]
    if time_s >= keyframes[-1][0]:
        return keyframes[-1][1]
    for (left_t, left), (right_t, right) in zip(keyframes, keyframes[1:]):
        if left_t <= time_s <= right_t:
            alpha = (time_s - left_t) / (right_t - left_t)
            return tuple(int(round(a + alpha * (b - a))) for a, b in zip(left, right))
    return keyframes[-1][1]


def build_tracks(capture, targets, start_frame, end_frame, fps, source_start, scale):
    tracks = {target.key: {} for target in targets}
    for target in targets:
        for (left_t, left_box), (right_t, right_box) in zip(target.keyframes, target.keyframes[1:]):
            left_frame = max(start_frame, round((source_start + left_t) * fps))
            right_frame = min(end_frame, round((source_start + right_t) * fps))
            if right_frame < left_frame:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, left_frame)
            frames = []
            for _ in range(right_frame - left_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
            if not frames:
                continue
            forward = track_direction(frames, scaled_box(left_box, scale))
            backward = track_direction(frames, scaled_box(right_box, scale), reverse=True)
            denominator = max(1, len(frames) - 1)
            for offset, (forward_box, backward_box) in enumerate(zip(forward, backward)):
                alpha = offset / denominator
                fused = tuple(((1 - alpha) * f + alpha * b) / scale for f, b in zip(forward_box, backward_box))
                tracks[target.key][left_frame + offset] = tuple(int(round(v)) for v in fused)
        for frame_index in range(start_frame, end_frame + 1):
            if frame_index not in tracks[target.key]:
                tracks[target.key][frame_index] = interpolate(
                    target.keyframes, frame_index / fps - source_start
                )
    return tracks


def open_encoder(path, width, height, fps):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def load_font(font_path: str | None, size: int):
    candidates = [font_path] if font_path else []
    candidates += [
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def draw_targets(frame, targets, boxes, font):
    output = frame.copy()
    height, width = output.shape[:2]
    for target in targets:
        x, y, w, h = boxes[target.key]
        x, y = max(0, x), max(0, y)
        w, h = min(w, width - x - 1), min(h, height - y - 1)
        cv2.rectangle(output, (x, y), (x + w, y + h), target.color_bgr, 5, cv2.LINE_AA)
    image = Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for target in targets:
        x, y, _, _ = boxes[target.key]
        x, y = max(0, x), max(0, y)
        text_box = draw.textbbox((0, 0), target.label, font=font)
        text_w, text_h = text_box[2] - text_box[0], text_box[3] - text_box[1]
        label_top = max(0, y - text_h - 18)
        color_rgb = target.color_bgr[::-1]
        draw.rectangle((x, label_top, x + text_w + 22, y), fill=color_rgb)
        draw.text((x + 11, label_top + 4), target.label, font=font, fill=(10, 10, 10))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--tracking-scale", type=float, default=0.5)
    parser.add_argument("--font")
    parser.add_argument("--font-size", type=int, default=36)
    args = parser.parse_args()

    if args.end <= args.start or not 0 < args.tracking_scale <= 1:
        raise ValueError("end must exceed start and tracking-scale must be in (0, 1]")
    targets = load_targets(args.config, args.end - args.start)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or args.output.with_suffix(".csv")

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.input}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    start_frame = round(args.start * fps)
    end_frame = round(args.end * fps)

    print("Building bidirectional per-frame tracks...")
    tracks = build_tracks(capture, targets, start_frame, end_frame, fps, args.start, args.tracking_scale)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    font = load_font(args.font, args.font_size)
    encoder = open_encoder(args.output, width, height, fps)
    if encoder.stdin is None:
        raise RuntimeError("Could not open ffmpeg input")

    try:
        with csv_path.open("w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["source_frame", "source_time_s", "step_time_s", "object", "label", "visible", "x", "y", "width", "height"])
            for frame_index in range(start_frame, end_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    break
                boxes = {target.key: tracks[target.key][frame_index] for target in targets}
                for target in targets:
                    x, y, w, h = boxes[target.key]
                    writer.writerow([frame_index, f"{frame_index / fps:.3f}", f"{frame_index / fps - args.start:.3f}", target.key, target.label, 1, x, y, w, h])
                encoder.stdin.write(draw_targets(frame, targets, boxes, font).tobytes())
    finally:
        capture.release()
        encoder.stdin.close()
        return_code = encoder.wait()
        if return_code:
            raise RuntimeError(f"ffmpeg exited with status {return_code}")

    print(f"Wrote {args.output}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

