"""Opening Thumbnail ("Thumbnail mở đầu như clip gốc") frame picker & Japanese title card renderer."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .config import detect_capcut_jp_font
from .models import OpeningThumbnailConfig
from .source_cleaner import SourceCropBox


def _find_bold_jp_font_file() -> Optional[str]:
    """Locate a crisp bold Japanese TTF/TTC font for Pillow rendering."""
    windir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = [
        windir / "YuGothB.ttc",
        windir / "meiryob.ttc",
        windir / "YuGothM.ttc",
        windir / "meiryo.ttc",
        windir / "msgothic.ttc",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    cc_font = detect_capcut_jp_font()
    if cc_font and Path(cc_font).exists():
        return cc_font
    return None


def _hex_to_rgb(hex_color: str, default: tuple[int, int, int] = (255, 230, 0)) -> tuple[int, int, int]:
    h = (hex_color or "").lstrip("#")
    if len(h) != 6:
        return default
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return default


def _cover_crop_pil(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Scale and center-crop a PIL image to exactly fill target_w x target_h."""
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", (target_w, target_h), (18, 24, 38))
    scale = max(target_w / src_w, target_h / src_h)
    nw = max(target_w, int(round(src_w * scale)))
    nh = max(target_h, int(round(src_h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def extract_best_thumbnail_frame(
    source_paths: list[Path],
    crop_map: dict[str, SourceCropBox],
    output_path: Path,
) -> Path:
    """Pick the sharpest, well-lit, clean cropped frame across all source videos for the opening thumbnail."""
    best_frame = None
    best_score = -1.0

    for sp in source_paths:
        cap = cv2.VideoCapture(str(sp))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 2:
            cap.release()
            continue

        crop_box = crop_map.get(str(sp.resolve())) or SourceCropBox()
        sample_idxs = np.linspace(int(total * 0.10), int(total * 0.85), num=min(12, total), dtype=int)
        for idx in sample_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            y0 = int(fh * crop_box.top)
            y1 = max(y0 + 16, int(fh * (1.0 - crop_box.bottom)))
            x0 = int(fw * crop_box.left)
            x1 = max(x0 + 16, int(fw * (1.0 - crop_box.right)))
            cropped = frame[y0:y1, x0:x1]

            small = cv2.resize(cropped, (240, 135), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            luma = float(np.mean(gray))
            if luma < 25.0 or luma > 235.0:
                continue
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            sat = float(np.mean(hsv[:, :, 1]))
            luma_score = 1.0 - abs(luma - 120.0) / 130.0
            score = (sharp ** 0.5) * 0.6 + (sat / 255.0) * 18.0 + luma_score * 20.0
            if score > best_score:
                best_score = score
                best_frame = cropped
        cap.release()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if best_frame is not None:
        cv2.imwrite(str(output_path), best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    else:
        img = Image.new("RGB", (1080, 1920), (16, 22, 36))
        img.save(output_path, quality=92)
    return output_path.resolve()


def _wrap_title_lines(text: str, max_chars: int) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if "\n" in clean:
        return [ln.strip() for ln in clean.splitlines() if ln.strip()][:3]
    if len(clean) <= max_chars:
        return [clean]
    lines: list[str] = []
    cur = clean
    while len(cur) > max_chars and len(lines) < 2:
        # Prefer breaking on Japanese punctuation near max_chars
        split_at = max_chars
        for idx in range(min(len(cur) - 1, max_chars), max(3, max_chars // 2), -1):
            if cur[idx] in "。！？!?、,… ":
                split_at = idx + 1
                break
        lines.append(cur[:split_at].strip())
        cur = cur[split_at:].strip()
    if cur:
        lines.append(cur)
    return lines[:3]


def render_opening_thumbnail_assets(
    config: OpeningThumbnailConfig,
    width: int,
    height: int,
    out_dir: Path,
    fallback_frame_path: Optional[Path] = None,
) -> OpeningThumbnailConfig:
    """
    Generate two crisp target-sized opening thumbnail images:
    1. `thumb_bg.jpg`: clean cover-cropped background with subtle vignette (for CapCut Pro editable text layer)
    2. `thumb_card.jpg`: full opening thumbnail WITH Japanese hook title (for FFmpeg MP4 & CapCut draft_cover.jpg)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    src_img_path = None
    if config.source_image_path and Path(config.source_image_path).exists():
        src_img_path = Path(config.source_image_path)
    elif fallback_frame_path and fallback_frame_path.exists():
        src_img_path = fallback_frame_path

    if src_img_path:
        base = Image.open(src_img_path).convert("RGB")
        canvas = _cover_crop_pil(base, width, height)
    else:
        canvas = Image.new("RGB", (width, height), (18, 24, 38))

    # Slight punchy contrast/color boost so thumbnail pops like viral Japanese shorts
    canvas = ImageEnhance.Contrast(canvas).enhance(1.08)
    canvas = ImageEnhance.Color(canvas).enhance(1.08)

    bg_path = out_dir / "thumb_bg.jpg"
    card_path = out_dir / "thumb_card.jpg"

    if config.style_preset == "clean_image" or not config.title_text.strip():
        canvas.save(bg_path, quality=94)
        canvas.save(card_path, quality=94)
        config.bg_image_path = str(bg_path.resolve())
        config.card_image_path = str(card_path.resolve())
        return config

    # Add subtle top/bottom dark vignette onto background for strong Japanese title legibility
    rgba = canvas.convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    if config.style_preset == "hook_banner":
        # Dark gradient band in upper-center / lower-center where hook title sits
        band_y0 = int(height * 0.24)
        band_y1 = int(height * 0.56)
        odraw.rectangle([0, band_y0, width, band_y1], fill=(0, 0, 0, 125))
        # Subtle accent bars top & bottom of banner
        accent_rgb = _hex_to_rgb(config.title_color_hex)
        bar_h = max(4, int(height * 0.004))
        odraw.rectangle([int(width * 0.12), band_y0, int(width * 0.88), band_y0 + bar_h], fill=(*accent_rgb, 230))
        odraw.rectangle([int(width * 0.12), band_y1 - bar_h, int(width * 0.88), band_y1], fill=(*accent_rgb, 230))
        title_center_y = int(height * 0.40)
    else:
        # cinema_center: soft full vignette
        odraw.rectangle([0, 0, width, height], fill=(0, 0, 0, 95))
        title_center_y = int(height * 0.46)

    bg_with_vig = Image.alpha_composite(rgba, overlay).convert("RGB")
    bg_with_vig.save(bg_path, quality=94)

    # Render bold Japanese hook title onto thumb_card.jpg
    card = bg_with_vig.copy()
    draw = ImageDraw.Draw(card)
    font_file = _find_bold_jp_font_file()

    max_chars = 10 if height > width else 16
    lines = _wrap_title_lines(config.title_text, max_chars=max_chars)
    base_font_px = max(32, int(min(width, height) * (0.095 if height > width else 0.088)))

    def _load_font(px: int):
        if font_file:
            try:
                return ImageFont.truetype(font_file, px)
            except Exception:
                pass
        return ImageFont.load_default()

    # Auto-shrink font if a line overflows 86% canvas width
    font_px = base_font_px
    font = _load_font(font_px)
    while font_px > 22:
        max_line_w = max(draw.textbbox((0, 0), ln, font=font)[2] for ln in lines)
        if max_line_w <= width * 0.86:
            break
        font_px -= 4
        font = _load_font(font_px)

    line_gap = int(font_px * 0.28)
    line_heights = [draw.textbbox((0, 0), ln, font=font)[3] for ln in lines]
    total_text_h = sum(line_heights) + line_gap * max(0, len(lines) - 1)
    y_cursor = title_center_y - total_text_h // 2

    fill_rgb = _hex_to_rgb(config.title_color_hex, (255, 230, 0))
    stroke_rgb = _hex_to_rgb(config.stroke_color_hex, (0, 0, 0))
    stroke_w = max(3, int(round(font_px * 0.09)))

    for idx, ln in enumerate(lines):
        bbox = draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_w)
        lw = bbox[2] - bbox[0]
        lx = (width - lw) // 2
        # Subtle drop shadow
        draw.text((lx + 4, y_cursor + 5), ln, font=font, fill=(0, 0, 0), stroke_width=stroke_w, stroke_fill=(0, 0, 0))
        # Alternate line color slightly on 2-line hook banners for punchy JP look (yellow + white)
        line_fill = fill_rgb if idx == 0 else (255, 255, 255)
        draw.text((lx, y_cursor), ln, font=font, fill=line_fill, stroke_width=stroke_w, stroke_fill=stroke_rgb)
        y_cursor += line_heights[idx] + line_gap

    card.save(card_path, quality=94)
    config.bg_image_path = str(bg_path.resolve())
    config.card_image_path = str(card_path.resolve())
    return config
