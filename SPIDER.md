# Spider heartbeat extraction

`scripts/heartbeat/spider_heartbeat_extraction.py` tracks a user-selected polygon and
measures the largest connected color component inside it.

Pipeline:

```text
saved polygon → template-match box movement → BGR color range mask
→ largest connected component → area over time → frequency estimate
```

### Configure and run

Edit `VIDEO_NAME` near the top of the script. Video paths follow this pattern:

```text
data/2026-11-18 Andrew's new videoset/spiders/<VIDEO_NAME>.MP4
```

Run with the project virtual environment:

```bash
./.venv/bin/python scripts/heartbeat/spider_heartbeat_extraction.py
```

First run:

1. Click polygon corners around the object and press Enter.
2. Click one representative color pixel inside the polygon and press Enter.

The polygon and `blue_sample_bgr` are saved in:

```text
output/heartbeat/spiders/<VIDEO_NAME>.json
```

Later runs reuse that JSON; no selection window appears unless the JSON is
missing or the saved color value is removed.

### Outputs

For `<VIDEO_NAME>`, the script writes:

```text
<VIDEO_NAME>_overlay.mp4   original video + tracked polygon + mask overlay
<VIDEO_NAME>_box_mask.mp4  largest connected-component mask
<VIDEO_NAME>_area.csv      frame, seconds, area, normalized area
<VIDEO_NAME>_area.png      area plotted against seconds
<VIDEO_NAME>.json           polygon, BGR sample, heartbeat analysis
```

The terminal prints dominant frequency and estimated heartbeat:

```text
dominant frequency (Hz) × 60 = BPM
```

`COLOR_RANGE_PERCENT` and `COLOR_RANGE_MIN_DELTA` control the BGR range around
the saved sample. `TEMPLATE_SEARCH_MARGIN` controls the search area for box
movement. `MAX_FRAMES = None` processes the full video.
