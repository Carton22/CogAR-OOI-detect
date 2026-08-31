#!/usr/bin/env python3
"""Render a video that shows gaze/object intersections in real time."""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SPECIAL_COLORS_BGR = {
    "salt_bottle": (80, 220, 255),
    "sugar_bottle": (80, 220, 100),
    "none": (180, 180, 180),
    "unknown": (120, 120, 120),
}
PALETTE_BGR = [
    (80, 220, 255),
    (80, 220, 100),
    (255, 160, 80),
    (220, 100, 255),
    (90, 180, 255),
    (255, 220, 90),
]


def load_font(size: int, font_path: str | None = None):
    candidates = [font_path] if font_path else []
    candidates += [
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def read_frame_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError(f"{path} contains no OOI frame rows")
    return rows


def read_object_rows(path: Path) -> dict[int, list[dict[str, str]]]:
    rows_by_frame: dict[int, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            rows_by_frame[int(row["source_frame"])].append(row)
    if not rows_by_frame:
        raise ValueError(f"{path} contains no object intersection rows")
    return rows_by_frame


def labels_by_object(object_rows: dict[int, list[dict[str, str]]]) -> dict[str, str]:
    labels = {}
    for rows in object_rows.values():
        for row in rows:
            labels.setdefault(row["object"], row.get("label") or row["object"])
    return labels


def colors_by_object(keys: list[str]) -> dict[str, tuple[int, int, int]]:
    colors = {}
    for index, key in enumerate(keys):
        colors[key] = SPECIAL_COLORS_BGR.get(key, PALETTE_BGR[index % len(PALETTE_BGR)])
    colors["none"] = SPECIAL_COLORS_BGR["none"]
    colors["unknown"] = SPECIAL_COLORS_BGR["unknown"]
    return colors


def label_for_ooi(current_ooi: str, labels: dict[str, str]) -> str:
    if current_ooi == "none":
        return "NONE"
    if current_ooi == "unknown":
        return "UNKNOWN"
    return labels.get(current_ooi, current_ooi).upper()


def draw_label_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font,
    fill: tuple[int, int, int, int],
    text_fill: tuple[int, int, int] = (10, 10, 10),
) -> None:
    x, y = xy
    pad = 10
    text_box = draw.textbbox((0, 0), text, font=font)
    width = text_box[2] - text_box[0]
    height = text_box[3] - text_box[1]
    draw.rounded_rectangle((x, y, x + width + pad * 2, y + height + pad * 2), radius=8, fill=fill)
    draw.text((x + pad, y + pad - 1), text, font=font, fill=text_fill)


def draw_panel(
    frame: np.ndarray,
    frame_row: dict[str, str],
    cumulative: dict[str, float],
    labels: dict[str, str],
    colors: dict[str, tuple[int, int, int]],
    object_switches: int,
    font,
    small_font,
) -> np.ndarray:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    current = frame_row["current_ooi"]
    color_rgb = colors.get(current, (190, 190, 190))[::-1]
    dwell_text = "    ".join(
        f"{labels.get(key, key).lower()}: {seconds:.1f}s"
        for key, seconds in cumulative.items()
    )

    panel_width = max(520, min(frame.shape[1] - 56, 420 + 18 * len(dwell_text)))
    draw.rounded_rectangle((28, 28, panel_width, 196), radius=14, fill=(0, 0, 0, 150))
    draw_label_box(draw, (48, 48), f"OOI: {label_for_ooi(current, labels)}", font, (*color_rgb, 235))
    draw.text((48, 112), f"step +{float(frame_row['step_time_s']):05.2f}s", font=small_font, fill=(255, 255, 255, 235))
    draw.text((48, 148), f"switches: {object_switches}    {dwell_text}", font=small_font, fill=(255, 255, 255, 235))

    composed = Image.alpha_composite(image, overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(composed), cv2.COLOR_RGB2BGR)


def draw_gaze(frame: np.ndarray, frame_row: dict[str, str]) -> None:
    if frame_row["gaze_valid"] != "1" or not frame_row["gaze_x"] or not frame_row["gaze_y"]:
        return
    x = int(round(float(frame_row["gaze_x"])))
    y = int(round(float(frame_row["gaze_y"])))
    cv2.circle(frame, (x, y), 18, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 12, (30, 30, 255), -1, cv2.LINE_AA)
    cv2.line(frame, (x - 28, y), (x + 28, y), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (x, y - 28), (x, y + 28), (255, 255, 255), 2, cv2.LINE_AA)


def draw_boxes(
    frame: np.ndarray,
    boxes: list[dict[str, str]],
    current_ooi: str,
    colors: dict[str, tuple[int, int, int]],
    font,
) -> None:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    height, width = frame.shape[:2]
    for box in boxes:
        key = box["object"]
        active = box["gaze_in_box"] == "1" and key == current_ooi
        color_rgb = colors.get(key, (0, 255, 0))[::-1]
        x = max(0, int(round(float(box["x"]))))
        y = max(0, int(round(float(box["y"]))))
        w = int(round(float(box["width"])))
        h = int(round(float(box["height"])))
        x2 = min(width - 1, x + w)
        y2 = min(height - 1, y + h)

        if active:
            overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle((x, y, x2, y2), fill=(*color_rgb, 60))
            image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(image)

        outline = (255, 255, 255) if active else color_rgb
        for offset in range(9 if active else 4):
            draw.rectangle((x - offset, y - offset, x2 + offset, y2 + offset), outline=outline)

        status = "LOOKING" if active else "AOI"
        text = f"{box.get('label') or key} {status}"
        text_box = draw.textbbox((0, 0), text, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        label_y = max(0, y - text_h - 18)
        label_fill = (255, 255, 255) if active else color_rgb
        draw.rectangle((x, label_y, x + text_w + 20, label_y + text_h + 12), fill=label_fill)
        draw.text((x + 10, label_y + 4), text, font=font, fill=(10, 10, 10))

    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def open_encoder(path: Path, width: int, height: int, fps: float):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def render(args: argparse.Namespace) -> None:
    frame_rows = read_frame_rows(args.ooi_frame_csv)
    object_rows = read_object_rows(args.object_intersections_csv)
    labels = labels_by_object(object_rows)
    object_keys = sorted(labels)
    colors = colors_by_object(object_keys)

    capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.input_video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        raise RuntimeError("Could not determine video FPS")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    encoder = open_encoder(args.output_video, width, height, fps)
    if encoder.stdin is None:
        raise RuntimeError("Could not open ffmpeg input")

    font = load_font(args.font_size, args.font)
    small_font = load_font(max(14, int(args.font_size * 0.78)), args.font)
    cumulative = {key: 0.0 for key in object_keys}
    previous_object_ooi: str | None = None
    object_switches = 0

    try:
        for frame_row in frame_rows:
            source_frame = int(frame_row["source_frame"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
            ok, frame = capture.read()
            if not ok:
                break

            current_ooi = frame_row["current_ooi"]
            if current_ooi in cumulative:
                cumulative[current_ooi] += 1.0 / fps
                if previous_object_ooi is None:
                    previous_object_ooi = current_ooi
                elif previous_object_ooi != current_ooi:
                    object_switches += 1
                    previous_object_ooi = current_ooi

            draw_boxes(frame, object_rows[source_frame], current_ooi, colors, small_font)
            draw_gaze(frame, frame_row)
            frame = draw_panel(frame, frame_row, cumulative, labels, colors, object_switches, font, small_font)
            encoder.stdin.write(frame.tobytes())
    finally:
        capture.release()
        encoder.stdin.close()
        return_code = encoder.wait()
        if return_code:
            raise RuntimeError(f"ffmpeg exited with status {return_code}")

    print(f"Wrote {args.output_video}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_video", type=Path)
    parser.add_argument("ooi_frame_csv", type=Path)
    parser.add_argument("object_intersections_csv", type=Path)
    parser.add_argument("output_video", type=Path)
    parser.add_argument("--font")
    parser.add_argument("--font-size", type=int, default=36)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    render(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
