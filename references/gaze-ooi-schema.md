# Gaze and OOI outputs

`scripts/gaze_aoi_intersections.py` expects an object-box CSV from `track_aoi_objects.py` and a projected gaze CSV with RGB pixel coordinates.

Accepted gaze coordinate column names include `gaze_x/gaze_y`, `gaze_x_px/gaze_y_px`, `rgb_x/rgb_y`, or `projected_x/projected_y`. Use `source_frame` for exact frame alignment when possible; otherwise include `source_time_s`.

The frame-level output contains:

- `source_frame`, `source_time_s`, `step_time_s`
- `gaze_x`, `gaze_y`, `gaze_valid`
- `current_ooi`: selected object key, `none`, or `unknown`
- `hit_object_count`, `hit_objects`

The object-level output contains one row per object per frame with `gaze_in_box`.

Use `scripts/render_gaze_ooi_video.py` with the frame-level and object-level CSVs to render a review video. The active intersected object is drawn with a white outline and `LOOKING` label; the panel shows current OOI, running object dwell, and running object-only switch count.

Raw MPS `general_eye_gaze.csv` yaw/pitch values are not pixel coordinates. Project them into the RGB camera first, or extract the projected marker from an RGB+gaze overlay video.
