# CogAR-OOI-detect

A reusable Codex Skill for offline Project Aria RGB object-AOI annotation.

It locates a task interval, exports coordinate-grid calibration frames, tracks user-selected objects with bidirectional CSRT, and produces:

- an H.264 video with labeled AOI boxes;
- a frame-level CSV containing timestamps and box coordinates;
- per-frame gaze/object intersections and current object-of-interest labels;
- a QA workflow for checking anchor and midpoint frames.

## Install as a Codex Skill

Clone this repository into your personal Skills directory:

```bash
mkdir -p ~/.codex/skills
git clone https://github.com/Carton22/CogAR-OOI-detect.git \
  ~/.codex/skills/aria-aoi-object-tracking
```

Restart Codex, then invoke:

```text
$aria-aoi-object-tracking
```

## Runtime dependencies

The tracking scripts require Python with OpenCV CSRT support, NumPy, and Pillow, plus `ffmpeg`:

```bash
python -m pip install -r requirements.txt
```

On macOS:

```bash
brew install ffmpeg
```

## Gaze to OOI workflow

After generating tracked object boxes, provide projected 2D gaze points in the same RGB pixel coordinate system. If you already have an RGB+gaze overlay video, extract the projected marker:

```bash
python scripts/extract_gaze_overlay_points.py raw_rgb.mp4 rgb_gaze.mp4 gaze_points.csv \
  --start 171.302 --end 204.131
```

Then intersect gaze with object boxes:

```bash
python scripts/gaze_aoi_intersections.py boxes.csv gaze_points.csv \
  --frame-csv ooi_by_frame.csv \
  --object-csv gaze_object_intersections.csv \
  --summary-json ooi_summary.json \
  --fps 5
```

`ooi_by_frame.csv` is the clean input for later dwell-time and switch-count analysis. `ooi_summary.json` also includes first-pass object dwell time and switch counts.

To make an inspection video with the current OOI reflected live:

```bash
python scripts/render_gaze_ooi_video.py rgb_gaze.mp4 ooi_by_frame.csv \
  gaze_object_intersections.csv gaze_ooi_overlay.mp4
```

## Scope

This Skill tracks object AOIs in an RGB video and intersects them with already-projected gaze points. It does not correct eye-gaze calibration errors or RGB/gaze clock synchronization.
