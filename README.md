# CogAR-OOI-detect

A reusable Codex Skill for offline Project Aria RGB object-AOI annotation.

It locates a task interval, exports coordinate-grid calibration frames, tracks user-selected objects with bidirectional CSRT, and produces:

- an H.264 video with labeled AOI boxes;
- a frame-level CSV containing timestamps and box coordinates;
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

## Scope

This Skill tracks object AOIs in an RGB video. It does not correct eye-gaze calibration errors or RGB/gaze clock synchronization.
