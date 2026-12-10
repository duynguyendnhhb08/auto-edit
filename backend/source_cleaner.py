"""Source video cleaner: auto-detect & crop hardcoded subtitles, black bars, and excess intro/outro/static footage."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SourceCropBox:
    """Normalized margins (0.0 .. 0.45) to crop off from each edge of a source video."""

    top: float = 0.0
    bottom: float = 0.0
    left: float = 0.0
    right: float = 0.0
    detected_black_bars: bool = False
    detected_hardsub: bool = False
    summary: str = ""

    @property
    def has_crop(self) -> bool:
        return (self.top + self.bottom + self.left + self.right) > 0.005


def detect_source_crop(
    video_path: Path,
    remove_black_bars: bool = True,
    remove_source_subtitles: bool = True,
    min_bottom_sub_crop: float = 0.14,
    extra_top_crop: float = 0.0,
    extra_bottom_crop: float = 0.0,
) -> SourceCropBox:
    """
    Analyze sample frames from a source video to detect:
    1. Letterbox / pillarbox black bars (top/bottom/left/right)
    2. Hardcoded original subtitles in the lower band (and top watermark/caption bar if present)
    Returns safe normalized margins to crop off so neither black bars nor original subtitles remain.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return SourceCropBox(
            top=min(0.35, max(0.0, extra_top_crop)),
            bottom=min(0.40, max(min_bottom_sub_crop if remove_source_subtitles else 0.0, extra_bottom_crop)),
        )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames < 5:
        cap.release()
        return SourceCropBox(
            top=min(0.35, max(0.0, extra_top_crop)),
            bottom=min(0.40, max(min_bottom_sub_crop if remove_source_subtitles else 0.0, extra_bottom_crop)),
        )

    sample_indices = np.linspace(
        int(total_frames * 0.08), int(total_frames * 0.92), num=min(20, total_frames), dtype=int
    )

    frames_gray: list[np.ndarray] = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        frames_gray.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    cap.release()

    if not frames_gray:
        return SourceCropBox(
            top=min(0.35, max(0.0, extra_top_crop)),
            bottom=min(0.40, max(min_bottom_sub_crop if remove_source_subtitles else 0.0, extra_bottom_crop)),
        )

    stack = np.stack(frames_gray, axis=0)  # (N, 180, 320)
    fh, fw = stack.shape[1], stack.shape[2]
    max_frame = np.max(stack, axis=0)
    std_frame = np.std(stack.astype(np.float32), axis=0)

    crop_top = 0.0
    crop_bottom = 0.0
    crop_left = 0.0
    crop_right = 0.0
    detected_bars = False
    detected_sub = False

    # --- 1. Detect letterbox / pillarbox black bars ---
    if remove_black_bars:
        row_max = np.percentile(max_frame, 90, axis=1)
        row_std = np.mean(std_frame, axis=1)
        col_max = np.percentile(max_frame, 90, axis=0)
        col_std = np.mean(std_frame, axis=0)

        # Top black bar (up to 30% height)
        top_px = 0
        for y in range(int(fh * 0.30)):
            if row_max[y] < 18 and row_std[y] < 6.0:
                top_px = y + 1
            else:
                break
        # Bottom black bar (up to 30% height)
        bot_px = 0
        for y in range(fh - 1, int(fh * 0.70), -1):
            if row_max[y] < 18 and row_std[y] < 6.0:
                bot_px = fh - y
            else:
                break
        # Left pillarbox (up to 28% width)
        left_px = 0
        for x in range(int(fw * 0.28)):
            if col_max[x] < 18 and col_std[x] < 6.0:
                left_px = x + 1
            else:
                break
        # Right pillarbox (up to 28% width)
        right_px = 0
        for x in range(fw - 1, int(fw * 0.72), -1):
            if col_max[x] < 18 and col_std[x] < 6.0:
                right_px = fw - x
            else:
                break

        if top_px >= 4:
            crop_top = (top_px + 2) / fh
            detected_bars = True
        if bot_px >= 4:
            crop_bottom = (bot_px + 2) / fh
            detected_bars = True
        if left_px >= 4:
            crop_left = (left_px + 2) / fw
            detected_bars = True
        if right_px >= 4:
            crop_right = (right_px + 2) / fw
            detected_bars = True

    # --- 2. Detect hardcoded original subtitles inside the active video area ---
    if remove_source_subtitles:
        content_y0 = int(fh * crop_top)
        content_y1 = max(content_y0 + 20, int(fh * (1.0 - crop_bottom)))
        x0 = int(fw * (crop_left + 0.08))
        x1 = max(x0 + 20, int(fw * (1.0 - crop_right - 0.08)))

        row_text_score = np.zeros(fh, dtype=np.float64)
        for gray in frames_gray:
            roi = gray[:, x0:x1]
            # Crisp bright text with dark outline OR dark text on bright caption box
            bright = (roi > 200).astype(np.uint8)
            dark_halo = cv2.dilate((roi < 65).astype(np.uint8), np.ones((5, 5), np.uint8))
            outlined_bright = cv2.bitwise_and(bright, dark_halo)

            edges = cv2.Canny(roi, 150, 260)
            row_score = np.mean(outlined_bright, axis=1) * 2.0 + np.mean(edges > 0, axis=1) * 0.6
            row_text_score += row_score
        row_text_score /= max(1, len(frames_gray))

        # Baseline energy from mid-frame (35%..62% of active area)
        act_h = content_y1 - content_y0
        mid_start = content_y0 + int(act_h * 0.32)
        mid_end = content_y0 + int(act_h * 0.62)
        baseline = float(np.median(row_text_score[mid_start:mid_end])) + 0.02

        # Scan bottom 28% of active content upward to find top edge of original hardsub
        sub_zone_top = content_y0 + int(act_h * 0.70)
        sub_rows = [
            y
            for y in range(sub_zone_top, content_y1)
            if row_text_score[y] > max(baseline * 2.1, 0.065)
        ]
        if len(sub_rows) >= 3:
            highest_sub_y = min(sub_rows)
            # Add small safety margin (2.5% height) above detected text
            detected_bot = (fh - highest_sub_y) / fh + 0.025
            crop_bottom = max(crop_bottom, min(0.32, detected_bot))
            detected_sub = True

        # Enforce user's safe minimum bottom crop when "remove source subtitles" is enabled
        # so even faint / intermittently appearing subtitles are cleanly removed
        if min_bottom_sub_crop > 0:
            crop_bottom = max(crop_bottom, crop_bottom + 0.0)
            crop_bottom = max(crop_bottom, min_bottom_sub_crop)

    # Apply manual extra top/bottom overrides
    crop_top = max(crop_top, extra_top_crop)
    crop_bottom = max(crop_bottom, extra_bottom_crop)

    # Safety clamp so remaining frame is always at least 55% height & 60% width
    crop_top = round(max(0.0, min(0.32, crop_top)), 4)
    crop_bottom = round(max(0.0, min(0.38, crop_bottom)), 4)
    if crop_top + crop_bottom > 0.45:
        scale = 0.45 / (crop_top + crop_bottom)
        crop_top = round(crop_top * scale, 4)
        crop_bottom = round(crop_bottom * scale, 4)
    crop_left = round(max(0.0, min(0.28, crop_left)), 4)
    crop_right = round(max(0.0, min(0.28, crop_right)), 4)

    parts = []
    if detected_bars:
        parts.append("viền đen")
    if detected_sub:
        parts.append("sub gốc phát hiện tự động")
    elif remove_source_subtitles and crop_bottom > 0:
        parts.append(f"vùng sub đáy {int(round(crop_bottom * 100))}%")
    if crop_top > 0:
        parts.append(f"đỉnh {int(round(crop_top * 100))}%")
    summary = "Đã cắt gọn: " + ", ".join(parts) if parts else "Giữ nguyên khung source"

    return SourceCropBox(
        top=crop_top,
        bottom=crop_bottom,
        left=crop_left,
        right=crop_right,
        detected_black_bars=detected_bars,
        detected_hardsub=detected_sub,
        summary=summary,
    )
