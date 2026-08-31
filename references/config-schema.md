# Tracking configuration

Use one JSON object with an `objects` array. Coordinates are pixels in the original video. Each bounding box is `[x, y, width, height]`; each keyframe time is seconds relative to `--start`.

```json
{
  "objects": [
    {
      "key": "salt",
      "label": "SALT",
      "color_bgr": [80, 220, 255],
      "keyframes": [
        {"time_s": 0, "bbox": [405, 585, 95, 175]},
        {"time_s": 2, "bbox": [410, 610, 100, 185]}
      ]
    },
    {
      "key": "sugar",
      "label": "SUGAR",
      "color_bgr": [80, 220, 100],
      "keyframes": [
        {"time_s": 0, "bbox": [865, 575, 120, 205]},
        {"time_s": 2, "bbox": [865, 610, 120, 180]}
      ]
    }
  ]
}
```

Requirements:

- `key` must be unique and CSV-safe.
- `label` is the text drawn above the box.
- `color_bgr` contains three integers from 0 to 255.
- Keyframes must be strictly increasing.
- The first keyframe must cover the selected interval start, normally `time_s: 0`.
- The last keyframe must reach or exceed `--end - --start`.
- Add keyframes more frequently than every two seconds during fast motion or partial occlusion.

