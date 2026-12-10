"""Reference Video & CapCut Draft Style Learner ("Học theo mẫu gốc")."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import (
    TEMPLATES_DIR,
    detect_capcut_drafts_dir,
    detect_capcut_jp_font,
    detect_windows_jp_font_name,
)
from .media_utils import extract_thumbnail, format_aspect_ratio, probe_media
from .models import StyleTemplate, SubtitleStyle


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def _detect_cuts_and_transitions(
    video_path: Path, sample_fps: float = 6.0
) -> tuple[list[float], str, float]:
    """Detect editorial cut boundaries and transition style from a reference video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video mẫu: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / native_fps) if native_fps > 0 and total_frames > 0 else 0.0
    step = max(1, int(round(native_fps / sample_fps)))

    prev_hist = None
    prev_gray = None
    diffs: list[tuple[float, float, float]] = []  # (timestamp, score, mean_luma)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            ts = frame_idx / native_fps if native_fps > 0 else 0.0
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mean_luma = float(np.mean(gray))

            if prev_hist is not None and prev_gray is not None:
                h_diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                mad = float(np.mean(np.abs(gray - prev_gray))) / 255.0
                score = 0.65 * h_diff + 0.35 * mad
                diffs.append((ts, score, mean_luma))

            prev_hist = hist
            prev_gray = gray
        frame_idx += 1

    cap.release()
    if duration <= 0 and diffs:
        duration = diffs[-1][0]

    if len(diffs) < 4:
        fallback_dur = min(duration, 4.0) if duration > 0 else 3.0
        return [round(fallback_dur, 2)], "hard_cut", 0.0

    scores = np.array([d[1] for d in diffs], dtype=np.float32)
    mean_s = float(np.mean(scores))
    std_s = float(np.std(scores))
    # Adaptive threshold with sensible floor so camera pan doesn't trigger false cuts
    threshold = max(0.28, mean_s + 2.3 * std_s)
    min_gap = 0.75  # Minimum 0.75s between cuts

    cut_times: list[float] = [0.0]
    dip_black_count = 0
    gradual_count = 0

    for i, (ts, sc, luma) in enumerate(diffs):
        if sc >= threshold and (ts - cut_times[-1]) >= min_gap:
            # Peak check within local window
            left_sc = diffs[i - 1][1] if i > 0 else 0.0
            right_sc = diffs[i + 1][1] if i + 1 < len(diffs) else 0.0
            if sc >= left_sc and sc >= right_sc:
                cut_times.append(ts)
                if luma < 22.0 or (i > 0 and diffs[i - 1][2] < 22.0):
                    dip_black_count += 1
                elif left_sc > threshold * 0.55 or right_sc > threshold * 0.55:
                    gradual_count += 1

    if duration > cut_times[-1] + 0.4:
        cut_times.append(duration)
    elif len(cut_times) == 1:
        cut_times.append(max(duration, 3.0))

    cut_durations = [
        round(cut_times[i + 1] - cut_times[i], 2)
        for i in range(len(cut_times) - 1)
        if (cut_times[i + 1] - cut_times[i]) >= 0.4
    ]

    if not cut_durations:
        cut_durations = [round(min(max(duration, 2.5), 4.5), 2)]

    num_cuts = max(1, len(cut_durations) - 1)
    if dip_black_count >= max(2, num_cuts * 0.35):
        transition_style, transition_dur = "dip_black", 0.3
    elif gradual_count >= max(2, num_cuts * 0.4):
        transition_style, transition_dur = "crossfade", 0.25
    else:
        transition_style, transition_dur = "hard_cut", 0.0

    return cut_durations, transition_style, transition_dur


def _detect_subtitle_style_from_video(video_path: Path, width: int, height: int) -> SubtitleStyle:
    """Heuristically detect subtitle Y-position, text color, and font size from reference frames."""
    cap = cv2.VideoCapture(str(video_path))
    default_style = SubtitleStyle(
        font_family=detect_windows_jp_font_name(),
        capcut_font_path=detect_capcut_jp_font(),
        font_size=9.5 if height > width else 7.5,
        color_hex="#FFFFFF",
        stroke_color_hex="#000000",
        stroke_width=3.0,
        position_y_ratio=0.78 if height >= width else 0.85,
        max_chars_per_line=15 if height > width else 24,
    )
    if not cap.isOpened():
        return default_style

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames < 10:
        cap.release()
        return default_style

    # Sample up to 18 evenly spaced frames
    sample_indices = np.linspace(
        int(total_frames * 0.08), int(total_frames * 0.92), num=min(18, total_frames), dtype=int
    )
    row_energy = np.zeros(100, dtype=np.float64)  # 100 vertical bins (0% to 100% height)
    bright_colors: list[np.ndarray] = []
    text_band_heights: list[float] = []

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        fh, fw = frame.shape[:2]
        # Focus on horizontal center 76% where subtitles typically live
        x0, x1 = int(fw * 0.12), int(fw * 0.88)
        roi = frame[:, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # High-contrast crisp edges characteristic of rendered subtitles
        edges = cv2.Canny(gray, 140, 260)
        # Also reward very bright or high-saturation glyph strokes surrounded by dark pixels
        bright_mask = (gray > 210).astype(np.uint8)
        dark_dilated = cv2.dilate((gray < 60).astype(np.uint8), np.ones((5, 5), np.uint8))
        outlined_text = cv2.bitwise_and(bright_mask, dark_dilated)

        combined = (edges.astype(np.float32) / 255.0) * 0.4 + outlined_text.astype(np.float32) * 1.6
        row_profile = np.mean(combined, axis=1)
        binned = cv2.resize(row_profile.reshape(-1, 1), (1, 100), interpolation=cv2.INTER_AREA).flatten()
        row_energy += binned

        # Collect dominant bright color from the strongest lower/mid subtitle band
        lower_y0, lower_y1 = int(fh * 0.55), int(fh * 0.94)
        sub_mask = outlined_text[lower_y0:lower_y1] > 0
        if np.count_nonzero(sub_mask) > 40:
            roi_lower = roi[lower_y0:lower_y1]
            pixels = roi_lower[sub_mask]  # BGR
            bright_colors.append(np.median(pixels, axis=0))
            ys = np.where(np.any(sub_mask, axis=1))[0]
            if len(ys) > 2:
                text_band_heights.append((ys[-1] - ys[0]) / float(fh))

    cap.release()

    # Search for strongest subtitle peak in typical subtitle zones (55%..92% or 10%..28%)
    search_mask = np.zeros(100, dtype=bool)
    search_mask[55:93] = True
    search_mask[10:26] = True
    masked_energy = np.where(search_mask, row_energy, 0.0)
    peak_bin = int(np.argmax(masked_energy))
    peak_val = float(masked_energy[peak_bin])
    median_val = float(np.median(row_energy[10:92])) + 1e-6

    if peak_val > median_val * 1.8 and peak_val > 0.35:
        default_style.position_y_ratio = round(max(0.12, min(0.90, peak_bin / 100.0)), 2)

    if bright_colors:
        med_bgr = np.median(np.array(bright_colors), axis=0)
        b, g, r = float(med_bgr[0]), float(med_bgr[1]), float(med_bgr[2])
        # Snap near-white to pure white, near-yellow to crisp yellow
        if r > 205 and g > 205 and b > 205:
            default_style.color_hex = "#FFFFFF"
        elif r > 210 and g > 195 and b < 130:
            default_style.color_hex = "#FFE600"
        else:
            default_style.color_hex = _rgb_to_hex(r, g, b)

    if text_band_heights:
        med_h_ratio = float(np.median(text_band_heights))
        # Rough mapping from subtitle band height ratio -> CapCut font size units (6..14)
        estimated_size = max(6.5, min(14.0, round(med_h_ratio * 150.0, 1)))
        default_style.font_size = estimated_size

    return default_style


def learn_from_video(video_path: str | Path, name: Optional[str] = None) -> StyleTemplate:
    """Analyze a reference video and save a reusable StyleTemplate."""
    p = Path(video_path)
    info = probe_media(p)
    if not info.has_video:
        raise ValueError("File mẫu gốc phải là file video.")

    cut_durations, transition_style, transition_dur = _detect_cuts_and_transitions(p)
    sub_style = _detect_subtitle_style_from_video(p, info.width, info.height)

    tid = f"tpl_{uuid.uuid4().hex[:10]}"
    thumb_path = TEMPLATES_DIR / f"{tid}.jpg"
    has_thumb = extract_thumbnail(p, thumb_path)

    arr = np.array(cut_durations, dtype=np.float32)
    tpl = StyleTemplate(
        id=tid,
        name=(name or p.stem).strip() or tid,
        source_type="reference_video",
        source_name=p.name,
        created_at=datetime.now().isoformat(timespec="seconds"),
        width=info.width or 1080,
        height=info.height or 1920,
        fps=info.fps or 30.0,
        aspect_ratio=format_aspect_ratio(info.width or 1080, info.height or 1920),
        reference_duration=info.duration,
        cut_durations=cut_durations,
        avg_cut_duration=round(float(np.mean(arr)), 2),
        min_cut_duration=round(float(np.min(arr)), 2),
        max_cut_duration=round(float(np.max(arr)), 2),
        std_cut_duration=round(float(np.std(arr)), 2),
        transition_style=transition_style,  # type: ignore[arg-type]
        transition_duration=transition_dur,
        subtitle_style=sub_style,
        preview_thumbnail=f"/data/templates/{tid}.jpg" if has_thumb else None,
        notes=f"Đã học {len(cut_durations)} nhịp cắt từ video mẫu ({info.width}x{info.height}, {info.fps:.0f}fps).",
    )
    save_template(tpl)
    return tpl


def list_local_capcut_drafts() -> list[dict]:
    """List existing CapCut PC projects so user can import a template directly from CapCut Pro."""
    drafts_dir = detect_capcut_drafts_dir()
    if not drafts_dir or not drafts_dir.exists():
        return []

    results = []
    for d in sorted(drafts_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        dc = d / "draft_content.json"
        if not dc.exists():
            continue
        try:
            obj = json.loads(dc.read_text(encoding="utf-8"))
        except Exception:
            continue
        tracks = obj.get("tracks") or []
        v_segs = sum(len(t.get("segments") or []) for t in tracks if t.get("type") == "video")
        t_segs = sum(len(t.get("segments") or []) for t in tracks if t.get("type") == "text")
        canvas = obj.get("canvas_config") or {}
        dur_s = round((obj.get("duration") or 0) / 1_000_000.0, 2)
        results.append(
            {
                "name": d.name,
                "path": str(d),
                "width": int(canvas.get("width") or 1080),
                "height": int(canvas.get("height") or 1920),
                "fps": float(obj.get("fps") or 30.0),
                "duration": dur_s,
                "video_segments": v_segs,
                "text_segments": t_segs,
                "modified_at": datetime.fromtimestamp(d.stat().st_mtime).isoformat(timespec="seconds"),
            }
        )
    return results


def learn_from_capcut_draft(draft_name: str, custom_name: Optional[str] = None) -> StyleTemplate:
    """Import exact style (canvas, cuts, subtitle color/size/position/font) from a CapCut PC draft."""
    drafts_dir = detect_capcut_drafts_dir()
    if not drafts_dir:
        raise FileNotFoundError("Không tìm thấy thư mục dự án CapCut trên máy.")
    draft_dir = drafts_dir / draft_name
    dc_path = draft_dir / "draft_content.json"
    if not dc_path.exists():
        raise FileNotFoundError(f"Không tìm thấy draft_content.json trong dự án CapCut '{draft_name}'.")

    obj = json.loads(dc_path.read_text(encoding="utf-8"))
    canvas = obj.get("canvas_config") or {}
    width = int(canvas.get("width") or 1080)
    height = int(canvas.get("height") or 1920)
    fps = float(obj.get("fps") or 30.0)
    duration_s = round((obj.get("duration") or 0) / 1_000_000.0, 2)

    tracks = obj.get("tracks") or []
    materials = obj.get("materials") or {}

    # 1. Extract video cut durations
    cut_durations: list[float] = []
    for tr in tracks:
        if tr.get("type") == "video" and tr.get("segments"):
            for seg in tr["segments"]:
                trange = seg.get("target_timerange") or {}
                d_sec = round(float(trange.get("duration") or 0) / 1_000_000.0, 2)
                if d_sec >= 0.4:
                    cut_durations.append(d_sec)
            break

    # If the CapCut draft had only 1 single long unedited video, use sensible rhythm (3.5s)
    if len(cut_durations) <= 1 and (not cut_durations or cut_durations[0] > 12.0):
        cut_durations = [3.0, 3.8, 2.8, 4.2, 3.5, 4.0]

    # 2. Extract exact subtitle style from the first text segment & material
    sub_style = SubtitleStyle(
        font_family=detect_windows_jp_font_name(),
        capcut_font_path=detect_capcut_jp_font(),
        font_size=9.5 if height > width else 7.5,
        position_y_ratio=0.78,
        max_chars_per_line=15 if height > width else 24,
    )
    texts_by_id = {t.get("id"): t for t in (materials.get("texts") or [])}
    for tr in tracks:
        if tr.get("type") == "text" and tr.get("segments"):
            seg0 = tr["segments"][0]
            y_val = float(((seg0.get("clip") or {}).get("transform") or {}).get("y") or -0.56)
            sub_style.position_y_ratio = round(max(0.08, min(0.92, (1.0 - y_val) / 2.0)), 2)

            mat = texts_by_id.get(seg0.get("material_id"))
            if mat:
                raw_content = mat.get("content") or ""
                try:
                    cobj = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
                    styles = cobj.get("styles") or []
                    if styles:
                        s0 = styles[0]
                        if s0.get("size"):
                            sub_style.font_size = round(float(s0["size"]), 1)
                        color = (
                            ((s0.get("fill") or {}).get("content") or {}).get("solid") or {}
                        ).get("color")
                        if isinstance(color, list) and len(color) == 3:
                            sub_style.color_hex = _rgb_to_hex(
                                color[0] * 255, color[1] * 255, color[2] * 255
                            )
                        strokes = s0.get("strokes") or []
                        if strokes:
                            st0 = strokes[0]
                            scolor = (
                                ((st0.get("content") or {}).get("solid") or {}).get("color")
                            )
                            if isinstance(scolor, list) and len(scolor) == 3:
                                sub_style.stroke_color_hex = _rgb_to_hex(
                                    scolor[0] * 255, scolor[1] * 255, scolor[2] * 255
                                )
                            if st0.get("width"):
                                sub_style.stroke_width = round(float(st0["width"]) * 35.0, 1)
                        if "bold" in s0:
                            sub_style.bold = bool(s0["bold"])
                except Exception:
                    pass
            break

    tid = f"tpl_{uuid.uuid4().hex[:10]}"
    arr = np.array(cut_durations, dtype=np.float32)

    # Copy draft_cover.jpg if available
    thumb_url = None
    cover = draft_dir / "draft_cover.jpg"
    if cover.exists():
        dst = TEMPLATES_DIR / f"{tid}.jpg"
        dst.write_bytes(cover.read_bytes())
        thumb_url = f"/data/templates/{tid}.jpg"

    tpl = StyleTemplate(
        id=tid,
        name=(custom_name or f"CapCut - {draft_name}").strip(),
        source_type="capcut_draft",
        source_name=draft_name,
        created_at=datetime.now().isoformat(timespec="seconds"),
        width=width,
        height=height,
        fps=fps,
        aspect_ratio=format_aspect_ratio(width, height),
        reference_duration=duration_s,
        cut_durations=cut_durations,
        avg_cut_duration=round(float(np.mean(arr)), 2),
        min_cut_duration=round(float(np.min(arr)), 2),
        max_cut_duration=round(float(np.max(arr)), 2),
        std_cut_duration=round(float(np.std(arr)), 2),
        transition_style="hard_cut",
        transition_duration=0.0,
        subtitle_style=sub_style,
        preview_thumbnail=thumb_url,
        notes=f"Nhập trực tiếp style từ CapCut Pro draft '{draft_name}' ({width}x{height}).",
    )
    save_template(tpl)
    return tpl


def save_template(tpl: StyleTemplate) -> Path:
    path = TEMPLATES_DIR / f"{tpl.id}.json"
    path.write_text(tpl.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_template(template_id: str) -> StyleTemplate:
    path = TEMPLATES_DIR / f"{template_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy mẫu '{template_id}'.")
    return StyleTemplate.model_validate_json(path.read_text(encoding="utf-8"))


def list_templates() -> list[StyleTemplate]:
    templates = []
    for p in sorted(TEMPLATES_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            templates.append(StyleTemplate.model_validate_json(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return templates


def delete_template(template_id: str) -> bool:
    p = TEMPLATES_DIR / f"{template_id}.json"
    thumb = TEMPLATES_DIR / f"{template_id}.jpg"
    deleted = False
    if p.exists():
        p.unlink()
        deleted = True
    if thumb.exists():
        thumb.unlink()
    return deleted


def ensure_default_template() -> StyleTemplate:
    """Create a sensible Japanese Shorts 9:16 preset if no templates exist yet."""
    existing = list_templates()
    if existing:
        return existing[0]
    tpl = StyleTemplate(
        id="tpl_default_jp_shorts",
        name="Mẫu Mặc Định — JP Shorts 9:16 (Nhịp nhanh <8s)",
        source_type="custom",
        source_name="preset",
        created_at=datetime.now().isoformat(timespec="seconds"),
        width=1080,
        height=1920,
        fps=30.0,
        aspect_ratio="9:16",
        reference_duration=30.0,
        cut_durations=[2.5, 3.2, 4.0, 2.8, 3.5, 4.5, 3.0, 3.8, 2.7],
        avg_cut_duration=3.33,
        min_cut_duration=2.5,
        max_cut_duration=4.5,
        std_cut_duration=0.63,
        transition_style="hard_cut",
        transition_duration=0.0,
        subtitle_style=SubtitleStyle(
            font_family=detect_windows_jp_font_name(),
            capcut_font_path=detect_capcut_jp_font(),
            font_size=10.0,
            color_hex="#FFFFFF",
            stroke_color_hex="#000000",
            stroke_width=3.5,
            position_y_ratio=0.78,
            bold=True,
            max_chars_per_line=14,
        ),
        notes="Mẫu chuẩn cho video dọc tiếng Nhật (TikTok/Shorts/Reels). Bạn có thể tải video mẫu gốc của riêng mình để tool học theo!",
    )
    save_template(tpl)
    return tpl
