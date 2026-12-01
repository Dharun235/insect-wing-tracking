#!/usr/bin/env python3
"""Track polygon, keep largest color component, and measure its area."""

import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Edit settings here.
VIDEO_NAME = "gold-16"
VIDEO_PATH = f"data/2026-11-18 Andrew's new videoset/spiders/{VIDEO_NAME}.MP4"
CONFIG_PATH = f"output/heartbeat/spiders/{VIDEO_NAME}.json"
OVERLAY_VIDEO_PATH = f"output/heartbeat/spiders/{VIDEO_NAME}_overlay.mp4"
MASK_VIDEO_PATH = f"output/heartbeat/spiders/{VIDEO_NAME}_box_mask.mp4"
AREA_DATA_PATH = f"output/heartbeat/spiders/{VIDEO_NAME}_area.csv"
AREA_PLOT_PATH = f"output/heartbeat/spiders/{VIDEO_NAME}_area.png"

MAX_FRAMES = None  # None = full video

TEMPLATE_SEARCH_MARGIN = 1.0
TEMPLATE_MATCH_METHOD = cv2.TM_CCOEFF_NORMED
MIN_TEMPLATE_SCORE = 0.20
COLOR_RANGE_PERCENT = 100
COLOR_RANGE_MIN_DELTA = 8
OVERLAY_ALPHA = 0.45


def select_polygon(frame: np.ndarray) -> np.ndarray:
    points: list[tuple[int, int]] = []
    canvas = frame.copy()
    window = "Select bounding box"

    def click(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, click)
    print("Click box corners. ENTER finishes. R resets. ESC cancels.")
    while True:
        canvas[:] = frame
        if points:
            polygon = np.asarray(points, dtype=np.int32)
            cv2.polylines(canvas, [polygon], False, (0, 255, 255), 2)
            for point in points:
                cv2.circle(canvas, point, 5, (0, 255, 255), -1)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and len(points) >= 3:
            break
        if key == ord("r"):
            points.clear()
        if key == 27:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            raise RuntimeError("Bounding-box selection cancelled")
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return np.asarray(points, dtype=np.int32)


def select_color_pixel(frame: np.ndarray, polygon: np.ndarray) -> list[int]:
    point: list[tuple[int, int]] = []
    window = "Select color pixel"
    canvas = frame.copy()

    def click(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            point[:] = [(x, y)]

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, click)
    print("Click target color inside box. ENTER saves. ESC cancels.")
    while True:
        canvas[:] = frame
        cv2.polylines(canvas, [polygon], True, (0, 255, 255), 2)
        inside = False
        if point:
            x, y = point[0]
            inside = cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0
            cv2.circle(canvas, (x, y), 8, (255, 255, 255), 2)
            cv2.putText(
                canvas,
                f"BGR={frame[y, x].tolist()} {'OK' if inside else 'OUTSIDE'}",
                (x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and point and inside:
            x, y = point[0]
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            return frame[y, x].tolist()
        if key == 27:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            raise RuntimeError("Color-pixel selection cancelled")


def load_or_select_config(frame: np.ndarray) -> tuple[np.ndarray, list[int]]:
    path = Path(CONFIG_PATH)
    config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if path.exists():
        polygon = np.asarray(config["polygon_points"], dtype=np.int32)
    else:
        polygon = select_polygon(frame)
        config["polygon_points"] = polygon.tolist()

    if "blue_sample_bgr" in config:
        sample_bgr = config["blue_sample_bgr"]
    else:
        sample_bgr = select_color_pixel(frame, polygon)
    if len(sample_bgr) != 3:
        raise ValueError("blue_sample_bgr must contain 3 BGR values")
    config["blue_sample_bgr"] = [int(np.clip(value, 0, 255)) for value in sample_bgr]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved settings: {path}")
    return polygon, config["blue_sample_bgr"]


def polygon_mask(shape: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def match_box(
    frame_gray: np.ndarray,
    template: np.ndarray,
    polygon: np.ndarray,
) -> np.ndarray:
    """Use every template pixel to find box translation in current frame."""
    x, y, width, height = cv2.boundingRect(polygon)
    margin = int(max(width, height) * TEMPLATE_SEARCH_MARGIN)
    frame_height, frame_width = frame_gray.shape
    left = max(0, x - margin)
    top = max(0, y - margin)
    right = min(frame_width, x + width + margin)
    bottom = min(frame_height, y + height + margin)
    search = frame_gray[top:bottom, left:right]

    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return polygon

    result = cv2.matchTemplate(search, template, TEMPLATE_MATCH_METHOD)
    _min_value, max_value, _min_location, max_location = cv2.minMaxLoc(result)
    if max_value < MIN_TEMPLATE_SCORE:
        return polygon

    moved = polygon.copy()
    moved[:, 0] += left + max_location[0] - x
    moved[:, 1] += top + max_location[1] - y
    moved[:, 0] = np.clip(moved[:, 0], 0, frame_width - 1)
    moved[:, 1] = np.clip(moved[:, 1], 0, frame_height - 1)
    return moved


def blue_mask(
    frame: np.ndarray,
    box_mask: np.ndarray,
    sample_bgr: list[int],
) -> np.ndarray:
    sample = np.asarray(sample_bgr, dtype=np.float32)
    delta = np.maximum(
        sample * COLOR_RANGE_PERCENT / 100.0,
        COLOR_RANGE_MIN_DELTA,
    )
    lower = np.uint8(np.clip(sample - delta, 0, 255))
    upper = np.uint8(np.clip(sample + delta, 0, 255))
    color_mask = cv2.inRange(frame, lower, upper)
    return cv2.bitwise_and(color_mask, box_mask)


def largest_component(mask: np.ndarray) -> tuple[np.ndarray, int]:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if count <= 1:
        return np.zeros_like(mask), 0
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = np.uint8(labels == largest_label) * 255
    area = int(stats[largest_label, cv2.CC_STAT_AREA])
    return component, area


def estimate_dominant_frequency(area_values: list[int], fps: float) -> float | None:
    values = np.asarray(area_values, dtype=np.float64)
    if values.size == 0:
        return None

    variation = float(np.max(values) - np.min(values))
    if values.size < 10 or variation == 0:
        return None

    smooth_window = max(3, int(round(fps * 0.1)))
    kernel = np.ones(smooth_window, dtype=np.float64) / smooth_window
    smooth = np.convolve(values, kernel, mode="same")
    frequencies = np.fft.rfftfreq(smooth.size, d=1.0 / fps)
    spectrum = np.abs(np.fft.rfft(smooth - np.mean(smooth)))
    valid = (frequencies >= 0.2) & (frequencies <= 5.0)
    if not np.any(valid):
        return None
    return float(frequencies[valid][np.argmax(spectrum[valid])])


def print_area_summary(area_values: list[int], fps: float) -> float | None:
    dominant_frequency = estimate_dominant_frequency(area_values, fps)
    print("\nHeartbeat summary")
    if dominant_frequency is None:
        print("  Dominant frequency: unavailable")
        print("  Heartbeat: unavailable")
        return None
    heartbeat = dominant_frequency * 60.0
    print(f"  Dominant frequency: {dominant_frequency:.3f} Hz")
    print(f"  Calculation: {dominant_frequency:.3f} Hz × 60 = {heartbeat:.1f} BPM")
    return dominant_frequency


def main() -> None:
    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError("Could not read first frame")

    height, width = frame.shape[:2]
    polygon, sample_bgr = load_or_select_config(frame)
    polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)

    first_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    template_x, template_y, template_width, template_height = cv2.boundingRect(polygon)
    template = first_gray[
        template_y:template_y + template_height,
        template_x:template_x + template_width,
    ].copy()

    output_path = Path(OVERLAY_VIDEO_PATH)
    mask_path = Path(MASK_VIDEO_PATH)
    area_path = Path(AREA_DATA_PATH)
    plot_path = Path(AREA_PLOT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    area_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    overlay_writer = cv2.VideoWriter(
        str(output_path), fourcc, fps, (width, height)
    )
    mask_writer = cv2.VideoWriter(
        str(mask_path), fourcc, fps, (width, height)
    )
    if not overlay_writer.isOpened() or not mask_writer.isOpened():
        capture.release()
        overlay_writer.release()
        mask_writer.release()
        raise RuntimeError("Could not create output videos")

    frame_number = 0
    area_frames: list[float] = []
    area_values: list[int] = []
    area_file = area_path.open("w", newline="", encoding="utf-8")
    area_writer = csv.writer(area_file)
    area_writer.writerow(["frame", "time_sec", "area_px", "area_percent_first_frame"])
    first_area = None
    try:
        with tqdm(total=MAX_FRAMES, desc="Processing", unit="frame") as progress:
            while ok and (MAX_FRAMES is None or frame_number < MAX_FRAMES):
                if frame_number > 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    polygon = match_box(gray, template, polygon)

                box_mask = polygon_mask((height, width), polygon)
                color_mask = blue_mask(frame, box_mask, sample_bgr)
                mask, area_px = largest_component(color_mask)
                if first_area is None:
                    first_area = max(area_px, 1)
                area_percent = 100.0 * area_px / first_area
                time_sec = frame_number / fps
                area_writer.writerow(
                    [frame_number, f"{time_sec:.4f}", area_px, f"{area_percent:.4f}"]
                )
                area_frames.append(time_sec)
                area_values.append(area_px)
                alpha = (mask.astype(np.float32) / 255.0 * OVERLAY_ALPHA)[:, :, None]
                blue_layer = np.zeros_like(frame)
                blue_layer[:, :, 0] = 255
                overlay = np.uint8(
                    frame.astype(np.float32) * (1.0 - alpha)
                    + blue_layer.astype(np.float32) * alpha
                )
                cv2.polylines(overlay, [polygon], True, (0, 255, 255), 2)
                x, y, box_width, box_height = cv2.boundingRect(polygon)
                cv2.rectangle(
                    overlay,
                    (x, y),
                    (x + box_width, y + box_height),
                    (255, 0, 255),
                    2,
                )
                overlay_writer.write(overlay)
                mask_writer.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))

                frame_number += 1
                progress.update(1)
                ok, frame = capture.read()
    finally:
        capture.release()
        overlay_writer.release()
        mask_writer.release()
        area_file.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    print(f"Saved overlay: {output_path}")
    print(f"Saved mask: {mask_path}")
    print(f"Saved area data: {area_path}")
    plt.figure(figsize=(12, 4))
    plt.plot(area_frames, area_values, linewidth=1)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Largest-component area (pixels)")
    plt.title(f"{VIDEO_NAME}: mask area over time")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    dominant_frequency = print_area_summary(area_values, fps)
    config_path = Path(CONFIG_PATH)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["heartbeat_analysis"] = {
        "dominant_frequency_hz": dominant_frequency,
        "estimated_bpm": None
        if dominant_frequency is None
        else dominant_frequency * 60.0,
        "calculation": "dominant_frequency_hz * 60",
        "fps": fps,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved heartbeat values: {config_path}")
    print(f"Saved area plot: {plot_path}")


if __name__ == "__main__":
    main()
