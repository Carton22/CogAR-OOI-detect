#!/usr/bin/env python3
"""Export full-resolution video frames with a pixel coordinate grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--grid", type=int, default=100)
    args = parser.parse_args()

    if args.end <= args.start or args.interval <= 0 or args.grid <= 0:
        raise ValueError("end must exceed start; interval and grid must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.input}")

    relative = 0.0
    count = 0
    while args.start + relative <= args.end + 1e-9:
        capture.set(cv2.CAP_PROP_POS_MSEC, (args.start + relative) * 1000.0)
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        for x in range(0, width, args.grid):
            cv2.line(frame, (x, 0), (x, height - 1), (255, 255, 255), 1)
            cv2.putText(frame, str(x), (x + 3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        for y in range(0, height, args.grid):
            cv2.line(frame, (0, y), (width - 1, y), (255, 255, 255), 1)
            cv2.putText(frame, str(y), (3, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"step +{relative:.1f}s",
            (max(10, width - 285), height - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            3,
        )
        output = args.output_dir / f"grid_{count:04d}_{relative:08.3f}s.jpg"
        cv2.imwrite(str(output), frame)
        count += 1
        relative += args.interval

    capture.release()
    print(f"Wrote {count} grid frames to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

