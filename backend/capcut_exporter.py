"""Native CapCut Pro Desktop Draft Exporter (CapCut 9.x compatible)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional

from .config import (
    OUTPUTS_DIR,
    detect_capcut_app_version,
    detect_capcut_drafts_dir,
    detect_capcut_jp_font,
    resolve_ffmpeg_binaries,
)
from .media_utils import extract_thumbnail, probe_media
from .models import SubtitleStyle, TimelineClip, TimelinePlan


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _us(seconds: float) -> int:
    return max(0, int(round(seconds * 1_000_000)))


def _hex_to_rgb_norm(hex_color: str) -> list[float]:
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) != 6:
        return [1.0, 1.0, 1.0]
    try:
        r = int(h[0:2], 16) / 255.0
        g = int(h[2:4], 16) / 255.0
        b = int(h[4:6], 16) / 255.0
        return [round(r, 4), round(g, 4), round(b, 4)]
    except ValueError:
        return [1.0, 1.0, 1.0]


def _sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned[:64] or f"AutoEdit_{int(time.time())}"


def _compute_cover_scale(src_w: int, src_h: int, canvas_w: int, canvas_h: int) -> float:
    """Compute CapCut clip.scale so source video fills the target canvas without black bars."""
    if src_w <= 0 or src_h <= 0 or canvas_w <= 0 or canvas_h <= 0:
        return 1.0
    fit_scale = min(canvas_w / src_w, canvas_h / src_h)
    cover_scale = max(canvas_w / src_w, canvas_h / src_h)
    if fit_scale <= 0:
        return 1.0
    ratio = cover_scale / fit_scale
    return round(ratio, 4) if abs(ratio - 1.0) > 0.02 else 1.0


def _render_image_to_clip(
    image_path: Path, output_mp4: Path, duration: float, width: int, height: int, fps: float
) -> Path:
    """Turn a crisp opening thumbnail image into a CapCut-native opening video clip."""
    ffmpeg, _ = resolve_ffmpeg_binaries()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    w = int(width) - (int(width) % 2)
    h = int(height) - (int(height) % 2)
    cmd = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-t",
        f"{duration:.3f}",
        "-an",
        "-vf",
        f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps:.3f},setsar=1,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-r",
        f"{fps:.3f}",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg lỗi khi tạo clip thumbnail mở đầu: {res.stderr[-300:]}")
    return output_mp4.resolve()


def _extract_clean_cropped_clip(clip: TimelineClip, output_mp4: Path) -> Path:
    """
    Physically extract a single <8s clip with black bars & original hardcoded subtitles cropped off.
    This guarantees 100% clean footage inside every CapCut Pro version and avoids bloating
    the CapCut draft folder with full-length raw source files.
    """
    ffmpeg, _ = resolve_ffmpeg_binaries()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    cw_f = max(0.2, 1.0 - clip.crop_left - clip.crop_right)
    ch_f = max(0.2, 1.0 - clip.crop_top - clip.crop_bottom)
    vf = (
        f"crop=max(2\\,trunc(iw*{cw_f:.4f}/2)*2):max(2\\,trunc(ih*{ch_f:.4f}/2)*2):"
        f"trunc(iw*{clip.crop_left:.4f}/2)*2:trunc(ih*{clip.crop_top:.4f}/2)*2,"
        "setsar=1,format=yuv420p"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{clip.source_start:.3f}",
        "-i",
        str(clip.source_path),
        "-t",
        f"{clip.source_duration:.3f}",
        "-an",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg lỗi khi cắt bỏ vùng sub gốc cho clip #{clip.order}: {res.stderr[-300:]}")
    return output_mp4.resolve()


def _build_text_material(
    text: str,
    style: SubtitleStyle,
    seg_start_s: float,
    words: list,
    font_path: str,
) -> dict:
    mat_id = _uid()
    rgb = _hex_to_rgb_norm(style.color_hex)
    stroke_rgb = _hex_to_rgb_norm(style.stroke_color_hex)
    bg_rgb = _hex_to_rgb_norm(style.bg_color_hex)

    style_entry: dict = {
        "fill": {
            "alpha": 1.0,
            "content": {
                "render_type": "solid",
                "solid": {"alpha": 1.0, "color": rgb},
            },
        },
        "font": {"id": "", "path": font_path},
        "bold": bool(style.bold),
        "range": [0, len(text)],
        "size": float(style.font_size),
    }
    if style.stroke_width > 0:
        style_entry["strokes"] = [
            {
                "content": {"solid": {"color": stroke_rgb}},
                "width": round(max(0.02, min(0.25, style.stroke_width / 35.0)), 4),
            }
        ]

    content_obj = {"styles": [style_entry], "text": text}
    content_json = json.dumps(content_obj, ensure_ascii=False, separators=(",", ":"))

    # Build word-level timing (ms relative to segment start), matching CapCut 9.x schema
    w_starts: list[int] = []
    w_ends: list[int] = []
    w_texts: list[str] = []
    for w in words or []:
        rel_s = max(0, int(round((w.start - seg_start_s) * 1000)))
        rel_e = max(rel_s + 20, int(round((w.end - seg_start_s) * 1000)))
        w_starts.append(rel_s)
        w_ends.append(rel_e)
        w_texts.append(w.text)

    align_map = {"left": 0, "center": 1, "right": 2}
    align_val = align_map.get(style.alignment, 1)

    return {
        "id": mat_id,
        "name": "",
        "type": "subtitle",
        "recognize_task_id": "",
        "recognize_text": text.replace("\n", ""),
        "recognize_model": "",
        "punc_model": "",
        "content": content_json,
        "base_content": content_json,
        "words": {"start_time": w_starts, "end_time": w_ends, "text": w_texts},
        "current_words": {"start_time": [], "end_time": [], "text": []},
        "global_alpha": 1.0,
        "combo_info": {"text_templates": []},
        "caption_template_info": {
            "resource_id": "",
            "third_resource_id": "",
            "resource_name": "",
            "category_id": "",
            "category_name": "",
            "effect_id": "",
            "request_id": "",
            "path": "",
            "is_new": False,
            "source_platform": 0,
        },
        "layer_weight": 1,
        "letter_spacing": 0.0,
        "line_spacing": 0.05,
        "alignment": align_val,
        "bold_width": 0.008 if style.bold else 0.0,
        "italic_degree": 0,
        "underline": False,
        "font_size": float(style.font_size),
        "font_path": font_path,
        "font_title": "none",
        "text_color": style.color_hex,
        "border_color": style.stroke_color_hex,
        "border_width": round(style.stroke_width / 35.0, 4),
        "border_alpha": 1.0 if style.stroke_width > 0 else 0.0,
        "background_color": style.bg_color_hex if style.bg_enabled else "",
        "background_alpha": float(style.bg_alpha) if style.bg_enabled else 0.0,
        "background_style": 1 if style.bg_enabled else 0,
        "background_round_radius": 0.15 if style.bg_enabled else 0.0,
        "has_shadow": True,
        "shadow_alpha": 0.65,
        "shadow_angle": -45.0,
        "shadow_color": "#000000",
        "shadow_distance": 4.0,
        "shadow_smoothing": 0.35,
        "check_flag": 7,
        "add_type": 2,
        "text_alpha": 1.0,
        "use_effect_default_color": True,
        "background_height": 0.14,
        "background_width": 0.14,
        "background_horizontal_offset": 0.0,
        "background_vertical_offset": 0.0,
        "text_curve": None,
        "text_loop_on_path": False,
        "offset_on_path": 0.0,
        "enable_path_typesetting": False,
        "text_exceeds_path_process_type": 0,
        "text_typesetting_paths": None,
        "typesetting": 0,
        "shape_clip_x": False,
        "shape_clip_y": False,
        "style_name": "",
        "sub_template_id": -1,
        "subtitle_keywords": None,
        "subtitle_template_original_fontsize": 0.0,
        "text_size": int(round(style.font_size * 3)),
        "text_to_audio_ids": [],
        "tts_auto_update": False,
        "is_rich_text": False,
        "ktv_color": "",
        "language": "ja",
        "line_feed": 1,
        "line_max_width": 0.86,
        "multi_language_current": "none",
        "original_size": [],
        "preset_category": "",
        "preset_category_id": "",
        "preset_has_set_alignment": False,
        "preset_id": "",
        "preset_index": 0,
        "preset_name": "",
        "fixed_height": -1.0,
        "fixed_width": -1.0,
        "force_apply_line_max_width": False,
        "group_id": "",
        "initial_scale": 1.0,
        "inner_padding": -1.0,
        "is_words_linear": False,
        "bg_color_rgb": bg_rgb,
    }


def _base_segment_fields(seg_id: str, material_id: str, target_start_us: int, target_dur_us: int) -> dict:
    return {
        "id": seg_id,
        "material_id": material_id,
        "source_timerange": None,
        "target_timerange": {"start": target_start_us, "duration": target_dur_us},
        "render_timerange": {"start": 0, "duration": 0},
        "desc": "",
        "state": 0,
        "speed": 1.0,
        "is_loop": False,
        "is_tone_modify": False,
        "reverse": False,
        "intensifies_audio": False,
        "cartoon": False,
        "volume": 1.0,
        "last_nonzero_volume": 1.0,
        "clip": {
            "scale": {"x": 1.0, "y": 1.0},
            "rotation": 0.0,
            "transform": {"x": 0.0, "y": 0.0},
            "flip": {"vertical": False, "horizontal": False},
            "alpha": 1.0,
        },
        "uniform_scale": {"on": True, "value": 1.0},
        "extra_material_refs": [],
        "render_index": 0,
        "keyframe_refs": [],
        "enable_lut": True,
        "enable_adjust": True,
        "enable_hsl": False,
        "visible": True,
        "group_id": "",
        "enable_color_curves": True,
        "enable_hsl_curves": True,
        "track_render_index": 0,
        "hdr_settings": {"intensity": 1.0, "mode": 1, "nits": 1000},
        "enable_color_wheels": True,
        "track_attribute": 0,
        "is_placeholder": False,
        "template_id": "",
        "enable_smart_color_adjust": False,
        "template_scene": "default",
        "common_keyframes": [],
        "caption_info": None,
        "responsive_layout": {
            "enable": False,
            "horizontal_pos_layout": 0,
            "size_layout": 0,
            "target_follow": "",
            "vertical_pos_layout": 0,
        },
        "enable_color_match_adjust": False,
        "enable_color_correct_adjust": False,
        "enable_adjust_mask": False,
        "raw_segment_id": "",
        "lyric_keyframes": None,
        "enable_video_mask": True,
        "digital_human_template_group_id": "",
        "color_correct_alg_result": "",
        "source": "segmentsourcenormal",
        "enable_mask_stroke": False,
        "enable_mask_shadow": False,
        "enable_color_adjust_pro": False,
        "segment_color_tag": "",
    }


def export_to_capcut_draft(
    plan: TimelinePlan,
    target_root: Optional[Path] = None,
    copy_media: bool = True,
    fill_canvas_cover: bool = True,
    register_in_capcut: bool = True,
) -> Path:
    """
    Generate a complete, native CapCut Pro 9.x project draft from a TimelinePlan.
    - Video track with every <8s clip (source_timerange + target_timerange)
    - Audio track with Japanese MP3
    - Text/Subtitle track with Japanese subtitles, font, style & word timings
    - Registers safely into CapCut's root_meta_info.json so it appears immediately in CapCut Pro.
    """
    # Safety check: verify every clip is strictly < 8.0s
    for c in plan.clips:
        if c.source_duration >= 8.0 or c.target_duration >= 8.0:
            raise ValueError(f"Clip #{c.order} vượt giới hạn 8 giây ({c.source_duration}s).")

    capcut_root = target_root or detect_capcut_drafts_dir()
    is_real_capcut_root = capcut_root is not None
    if capcut_root is None:
        capcut_root = OUTPUTS_DIR / "capcut_drafts"
        capcut_root.mkdir(parents=True, exist_ok=True)
        register_in_capcut = False

    base_name = _sanitize_folder_name(plan.project_name)
    draft_name = base_name
    draft_dir = capcut_root / draft_name
    suffix = 1
    while draft_dir.exists():
        draft_name = f"{base_name} ({suffix})"
        draft_dir = capcut_root / draft_name
        suffix += 1

    # Create standard CapCut 9.x directory tree
    timeline_uuid = _uid()
    draft_id = _uid()
    project_uuid = _uid()
    media_dir = draft_dir / "Resources" / "media"
    tl_dir = draft_dir / "Timelines" / timeline_uuid
    for d in (
        draft_dir,
        media_dir,
        draft_dir / "adjust_mask",
        draft_dir / "common_attachment",
        draft_dir / "matting",
        draft_dir / "qr_upload",
        draft_dir / "smart_crop",
        draft_dir / "subdraft",
        tl_dir / "attachment" / "patch",
        tl_dir / "common_attachment",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Stage audio & video clips cleanly into draft/Resources/media
    path_map: dict[str, Path] = {}

    def _stage_media(orig_path: str) -> Path:
        key = str(Path(orig_path).resolve())
        if key in path_map:
            return path_map[key]
        src = Path(orig_path)
        if copy_media and src.exists():
            dst = media_dir / src.name
            idx = 1
            while dst.exists():
                dst = media_dir / f"{src.stem}_{idx}{src.suffix}"
                idx += 1
            shutil.copy2(src, dst)
            path_map[key] = dst.resolve()
        else:
            path_map[key] = src.resolve()
        return path_map[key]

    staged_audio = _stage_media(plan.audio_path)

    # Per-clip resolved media: (staged_path, effective_source_start_s)
    clip_staged: dict[str, tuple[Path, float]] = {}
    for c in plan.clips:
        has_crop = (c.crop_top + c.crop_bottom + c.crop_left + c.crop_right) > 0.005
        if has_crop:
            clean_path = _extract_clean_cropped_clip(c, media_dir / f"clip_{c.order:03d}_clean.mp4")
            clip_staged[c.id] = (clean_path, 0.0)
        else:
            clip_staged[c.id] = (_stage_media(c.source_path), c.source_start)

    # Prepare opening thumbnail clip + CapCut cover image if enabled
    thumb = plan.opening_thumbnail
    thumb_clip_path: Optional[Path] = None
    thumb_has_editable_title = False
    if thumb and thumb.enabled and thumb.duration >= 0.3:
        use_img = None
        if thumb.style_preset != "clean_image" and thumb.title_text.strip() and thumb.bg_image_path and Path(thumb.bg_image_path).exists():
            use_img = Path(thumb.bg_image_path)
            thumb_has_editable_title = True
        elif thumb.card_image_path and Path(thumb.card_image_path).exists():
            use_img = Path(thumb.card_image_path)
        elif thumb.bg_image_path and Path(thumb.bg_image_path).exists():
            use_img = Path(thumb.bg_image_path)

        if use_img:
            thumb_clip_path = _render_image_to_clip(
                image_path=use_img,
                output_mp4=media_dir / "opening_thumbnail.mp4",
                duration=thumb.duration,
                width=plan.width,
                height=plan.height,
                fps=plan.fps or 30.0,
            )
        # Set CapCut project cover image to the complete thumbnail card!
        cover_src = thumb.card_image_path or thumb.bg_image_path
        if cover_src and Path(cover_src).exists():
            shutil.copy2(cover_src, draft_dir / "draft_cover.jpg")

    # Fallback cover thumbnail from first clean clip if opening thumbnail wasn't set
    if not (draft_dir / "draft_cover.jpg").exists() and plan.clips:
        first_path, first_ts = clip_staged[plan.clips[0].id]
        extract_thumbnail(first_path, draft_dir / "draft_cover.jpg", timestamp=first_ts)

    now_sec = int(time.time())
    now_us = int(time.time() * 1_000_000)
    total_dur_s = max(
        plan.audio_duration,
        max((c.target_start + c.target_duration for c in plan.clips), default=0.0),
    )
    total_dur_us = _us(total_dur_s)

    # Build materials & tracks
    materials: dict[str, list] = {
        "ai_translates": [],
        "audio_balances": [],
        "audio_effects": [],
        "audio_fades": [],
        "audio_track_indexes": [],
        "audios": [],
        "beats": [],
        "canvases": [],
        "chromas": [],
        "color_curves": [],
        "common_mask": [],
        "digital_humans": [],
        "drafts": [],
        "effects": [],
        "flowers": [],
        "green_screens": [],
        "handwrites": [],
        "hsl": [],
        "images": [],
        "log_color_wheels": [],
        "loudnesses": [],
        "manual_deformations": [],
        "masks": [],
        "material_animations": [],
        "material_colors": [],
        "multi_language_refs": [],
        "placeholder_infos": [],
        "placeholders": [],
        "plugin_effects": [],
        "primary_color_wheels": [],
        "realtime_denoises": [],
        "shapes": [],
        "smart_crops": [],
        "smart_relights": [],
        "sound_channel_mappings": [],
        "speeds": [],
        "stickers": [],
        "tail_leaders": [],
        "text_templates": [],
        "texts": [],
        "time_marks": [],
        "transitions": [],
        "video_effects": [],
        "video_trackings": [],
        "videos": [],
        "vocal_beautifys": [],
        "vocal_separations": [],
    }

    # --- 1. Video materials (deduplicated per staged video) & Video Track ---
    video_mat_id_by_src: dict[str, str] = {}
    video_info_by_src: dict[str, object] = {}
    meta_media_entries: list[dict] = []
    total_media_bytes = 0

    for c in plan.clips:
        staged, _eff_start = clip_staged[c.id]
        skey = str(staged)
        if skey not in video_mat_id_by_src:
            info = probe_media(staged)
            video_info_by_src[skey] = info
            total_media_bytes += info.file_size
            mat_id = _uid()
            video_mat_id_by_src[skey] = mat_id
            materials["videos"].append(
                {
                    "id": mat_id,
                    "unique_id": uuid.uuid4().hex,
                    "type": "video",
                    "duration": _us(info.duration),
                    "path": staged.as_posix(),
                    "media_path": "",
                    "local_id": "",
                    "has_audio": info.has_audio,
                    "reverse_path": "",
                    "intensifies_path": "",
                    "reverse_intensifies_path": "",
                    "intensifies_audio_path": "",
                    "cartoon_path": "",
                    "width": info.width or plan.width,
                    "height": info.height or plan.height,
                    "category_id": "",
                    "category_name": "local",
                    "material_id": "",
                    "material_name": staged.name,
                    "material_url": "",
                    "crop": {
                        "upper_left_x": 0.0,
                        "upper_left_y": 0.0,
                        "upper_right_x": 1.0,
                        "upper_right_y": 0.0,
                        "lower_left_x": 0.0,
                        "lower_left_y": 1.0,
                        "lower_right_x": 1.0,
                        "lower_right_y": 1.0,
                    },
                    "crop_ratio": "free",
                    "audio_fade": None,
                    "crop_scale": 1.0,
                    "extra_type_option": 0,
                    "check_flag": 62978047,
                    "source_platform": 0,
                }
            )
            meta_media_entries.append(
                {
                    "create_time": now_sec,
                    "duration": _us(info.duration),
                    "extra_info": staged.name,
                    "file_Path": staged.as_posix(),
                    "height": info.height or plan.height,
                    "id": str(uuid.uuid4()),
                    "import_time": now_sec,
                    "import_time_ms": now_us,
                    "metetype": "video",
                    "roughcut_time_range": {"duration": _us(info.duration), "start": 0},
                    "sub_time_range": {"duration": -1, "start": -1},
                    "type": 0,
                    "width": info.width or plan.width,
                }
            )

    video_segments: list[dict] = []

    # Prepend Opening Thumbnail video segment at 0.0s if enabled
    if thumb and thumb.enabled and thumb_clip_path and thumb_clip_path.exists():
        t_info = probe_media(thumb_clip_path)
        total_media_bytes += t_info.file_size
        t_mat_id = _uid()
        t_dur_us = _us(thumb.duration)
        materials["videos"].append(
            {
                "id": t_mat_id,
                "unique_id": uuid.uuid4().hex,
                "type": "video",
                "duration": _us(t_info.duration or thumb.duration),
                "path": thumb_clip_path.as_posix(),
                "media_path": "",
                "local_id": "",
                "has_audio": False,
                "reverse_path": "",
                "intensifies_path": "",
                "reverse_intensifies_path": "",
                "intensifies_audio_path": "",
                "cartoon_path": "",
                "width": t_info.width or plan.width,
                "height": t_info.height or plan.height,
                "category_id": "",
                "category_name": "local",
                "material_id": "",
                "material_name": thumb_clip_path.name,
                "material_url": "",
                "crop": {
                    "upper_left_x": 0.0,
                    "upper_left_y": 0.0,
                    "upper_right_x": 1.0,
                    "upper_right_y": 0.0,
                    "lower_left_x": 0.0,
                    "lower_left_y": 1.0,
                    "lower_right_x": 1.0,
                    "lower_right_y": 1.0,
                },
                "crop_ratio": "free",
                "audio_fade": None,
                "crop_scale": 1.0,
                "extra_type_option": 0,
                "check_flag": 62978047,
                "source_platform": 0,
            }
        )
        meta_media_entries.insert(
            0,
            {
                "create_time": now_sec,
                "duration": t_dur_us,
                "extra_info": thumb_clip_path.name,
                "file_Path": thumb_clip_path.as_posix(),
                "height": t_info.height or plan.height,
                "id": str(uuid.uuid4()),
                "import_time": now_sec,
                "import_time_ms": now_us,
                "metetype": "video",
                "roughcut_time_range": {"duration": t_dur_us, "start": 0},
                "sub_time_range": {"duration": -1, "start": -1},
                "type": 0,
                "width": t_info.width or plan.width,
            },
        )
        ts_id, tp_id, tc_id, tscm_id, tmc_id, tvs_id = _uid(), _uid(), _uid(), _uid(), _uid(), _uid()
        materials["speeds"].append({"id": ts_id, "type": "speed", "mode": 0, "speed": 1.0, "curve_speed": None})
        materials["placeholder_infos"].append(
            {"id": tp_id, "type": "placeholder_info", "error_path": "", "error_text": "", "meta_type": "none", "res_path": "", "res_text": ""}
        )
        materials["canvases"].append(
            {"id": tc_id, "type": "canvas_color", "color": "#000000", "blur": 0.0, "image": "", "album_image": "", "image_id": "", "image_name": "", "source_platform": 0, "team_id": ""}
        )
        materials["sound_channel_mappings"].append({"id": tscm_id, "type": "", "audio_channel_mapping": 0, "is_config_open": False})
        materials["material_colors"].append(
            {"id": tmc_id, "is_color_clip": False, "is_gradient": False, "solid_color": "", "gradient_angle": 90.0, "gradient_colors": [], "gradient_percents": [], "height": 0.0, "width": 0.0}
        )
        materials["vocal_separations"].append(
            {"id": tvs_id, "type": "vocal_separation", "choice": 0, "production_path": "", "removed_sounds": [], "time_range": None}
        )
        t_seg = _base_segment_fields(seg_id=_uid(), material_id=t_mat_id, target_start_us=0, target_dur_us=t_dur_us)
        t_seg["source_timerange"] = {"start": 0, "duration": min(t_dur_us, _us(t_info.duration or thumb.duration))}
        t_seg["volume"] = 0.0
        t_seg["extra_material_refs"] = [ts_id, tp_id, tc_id, tscm_id, tmc_id, tvs_id]
        video_segments.append(t_seg)

    for c in plan.clips:
        staged, eff_start = clip_staged[c.id]
        skey = str(staged)
        mat_id = video_mat_id_by_src[skey]
        info = video_info_by_src[skey]

        speed_id = _uid()
        canvas_id = _uid()
        scm_id = _uid()
        mcolor_id = _uid()
        vsep_id = _uid()
        ph_id = _uid()

        materials["speeds"].append(
            {"id": speed_id, "type": "speed", "mode": 0, "speed": float(c.speed), "curve_speed": None}
        )
        materials["canvases"].append(
            {
                "id": canvas_id,
                "type": "canvas_color",
                "color": "#000000",
                "blur": 0.0,
                "image": "",
                "album_image": "",
                "image_id": "",
                "image_name": "",
                "source_platform": 0,
                "team_id": "",
            }
        )
        materials["sound_channel_mappings"].append(
            {"id": scm_id, "type": "", "audio_channel_mapping": 0, "is_config_open": False}
        )
        materials["material_colors"].append(
            {
                "id": mcolor_id,
                "is_color_clip": False,
                "is_gradient": False,
                "solid_color": "",
                "gradient_angle": 90.0,
                "gradient_colors": [],
                "gradient_percents": [],
                "height": 0.0,
                "width": 0.0,
            }
        )
        materials["vocal_separations"].append(
            {"id": vsep_id, "type": "vocal_separation", "choice": 0, "production_path": "", "removed_sounds": [], "time_range": None}
        )
        materials["placeholder_infos"].append(
            {"id": ph_id, "type": "placeholder_info", "error_path": "", "error_text": "", "meta_type": "none", "res_path": "", "res_text": ""}
        )

        src_dur_us = _us(c.source_duration)
        if eff_start == 0.0 and getattr(info, "duration", 0) > 0:
            src_dur_us = min(src_dur_us, _us(info.duration))

        seg = _base_segment_fields(
            seg_id=_uid(),
            material_id=mat_id,
            target_start_us=_us(c.target_start),
            target_dur_us=_us(c.target_duration),
        )
        seg["source_timerange"] = {
            "start": _us(eff_start),
            "duration": src_dur_us,
        }
        seg["speed"] = float(c.speed)
        seg["volume"] = float(c.volume)
        seg["last_nonzero_volume"] = 1.0
        seg["extra_material_refs"] = [speed_id, ph_id, canvas_id, scm_id, mcolor_id, vsep_id]

        eff_w = getattr(info, "width", 0) or c.source_width
        eff_h = getattr(info, "height", 0) or c.source_height
        if fill_canvas_cover and eff_w > 0 and eff_h > 0:
            sc = _compute_cover_scale(eff_w, eff_h, plan.width, plan.height)
            seg["clip"]["scale"] = {"x": sc, "y": sc}

        video_segments.append(seg)

    # --- 2. Audio material & Audio Track (Japanese MP3) ---
    audio_info = probe_media(staged_audio)
    total_media_bytes += audio_info.file_size
    audio_mat_id = _uid()
    audio_dur_us = _us(plan.audio_duration or audio_info.duration)
    materials["audios"].append(
        {
            "id": audio_mat_id,
            "name": staged_audio.name,
            "path": staged_audio.as_posix(),
            "type": "extract_music",
            "duration": audio_dur_us,
            "category_id": "",
            "category_name": "local",
            "check_flag": 1,
            "effect_id": "",
            "formula_id": "",
            "intensifies_path": "",
            "local_material_id": str(uuid.uuid4()),
            "music_id": str(uuid.uuid4()),
            "request_id": "",
            "resource_id": "",
            "source_platform": 0,
            "team_id": "",
            "text_id": "",
            "tone_category_id": "",
            "tone_category_name": "",
            "tone_effect_id": "",
            "tone_effect_name": "",
            "tone_speaker": "",
            "tone_type": "",
            "video_id": "",
            "wave_points": [],
        }
    )
    meta_media_entries.append(
        {
            "create_time": now_sec,
            "duration": audio_dur_us,
            "extra_info": staged_audio.name,
            "file_Path": staged_audio.as_posix(),
            "height": 0,
            "id": str(uuid.uuid4()),
            "import_time": now_sec,
            "import_time_ms": now_us,
            "metetype": "music",
            "roughcut_time_range": {"duration": audio_dur_us, "start": 0},
            "sub_time_range": {"duration": -1, "start": -1},
            "type": 0,
            "width": 0,
        }
    )

    a_speed_id = _uid()
    a_scm_id = _uid()
    a_vsep_id = _uid()
    materials["speeds"].append({"id": a_speed_id, "type": "speed", "mode": 0, "speed": 1.0, "curve_speed": None})
    materials["sound_channel_mappings"].append(
        {"id": a_scm_id, "type": "", "audio_channel_mapping": 0, "is_config_open": False}
    )
    materials["vocal_separations"].append(
        {"id": a_vsep_id, "type": "vocal_separation", "choice": 0, "production_path": "", "removed_sounds": [], "time_range": None}
    )
    audio_seg = _base_segment_fields(
        seg_id=_uid(),
        material_id=audio_mat_id,
        target_start_us=0,
        target_dur_us=audio_dur_us,
    )
    audio_seg["source_timerange"] = {"start": 0, "duration": audio_dur_us}
    audio_seg["volume"] = 1.0
    audio_seg["extra_material_refs"] = [a_speed_id, a_scm_id, a_vsep_id]

    # --- 2b. Optional Background White Noise Track & Sound Effects Track ---
    extra_audio_tracks: list[dict] = []
    audio_mat_cache: dict[str, tuple[str, int]] = {}

    def _register_audio_material(staged_wav: Path, audio_type: str = "sound_effect") -> tuple[str, int]:
        nonlocal total_media_bytes
        key = str(staged_wav.resolve())
        if key in audio_mat_cache:
            return audio_mat_cache[key]
        ainfo = probe_media(staged_wav)
        total_media_bytes += ainfo.file_size
        mid = _uid()
        dur_us = _us(ainfo.duration)
        materials["audios"].append(
            {
                "id": mid,
                "name": staged_wav.name,
                "path": staged_wav.as_posix(),
                "type": audio_type,
                "duration": dur_us,
                "category_id": "",
                "category_name": "local",
                "check_flag": 1,
                "effect_id": "",
                "formula_id": "",
                "intensifies_path": "",
                "local_material_id": str(uuid.uuid4()),
                "music_id": str(uuid.uuid4()),
                "request_id": "",
                "resource_id": "",
                "source_platform": 0,
                "team_id": "",
                "text_id": "",
                "tone_category_id": "",
                "tone_category_name": "",
                "tone_effect_id": "",
                "tone_effect_name": "",
                "tone_speaker": "",
                "tone_type": "",
                "video_id": "",
                "wave_points": [],
            }
        )
        meta_media_entries.append(
            {
                "create_time": now_sec,
                "duration": dur_us,
                "extra_info": staged_wav.name,
                "file_Path": staged_wav.as_posix(),
                "height": 0,
                "id": str(uuid.uuid4()),
                "import_time": now_sec,
                "import_time_ms": now_us,
                "metetype": "music",
                "roughcut_time_range": {"duration": dur_us, "start": 0},
                "sub_time_range": {"duration": -1, "start": -1},
                "type": 0,
                "width": 0,
            }
        )
        audio_mat_cache[key] = (mid, dur_us)
        return mid, dur_us

    def _make_audio_seg(mat_id: str, start_us: int, dur_us: int, volume: float) -> dict:
        sp_id, sc_id, vs_id = _uid(), _uid(), _uid()
        materials["speeds"].append({"id": sp_id, "type": "speed", "mode": 0, "speed": 1.0, "curve_speed": None})
        materials["sound_channel_mappings"].append(
            {"id": sc_id, "type": "", "audio_channel_mapping": 0, "is_config_open": False}
        )
        materials["vocal_separations"].append(
            {"id": vs_id, "type": "vocal_separation", "choice": 0, "production_path": "", "removed_sounds": [], "time_range": None}
        )
        seg = _base_segment_fields(seg_id=_uid(), material_id=mat_id, target_start_us=start_us, target_dur_us=dur_us)
        seg["source_timerange"] = {"start": 0, "duration": dur_us}
        seg["volume"] = round(float(volume), 4)
        seg["last_nonzero_volume"] = round(max(0.05, float(volume)), 4)
        seg["extra_material_refs"] = [sp_id, sc_id, vs_id]
        return seg

    ad = plan.audio_design
    if ad is not None:
        # Track: Subtle White Noise Background Bed
        if ad.enable_white_noise and ad.noise_volume > 0.001 and ad.noise_file_path and Path(ad.noise_file_path).exists():
            staged_noise = _stage_media(ad.noise_file_path)
            n_mat_id, n_dur_us = _register_audio_material(staged_noise, audio_type="music")
            use_dur_us = min(n_dur_us, total_dur_us) if n_dur_us > 0 else total_dur_us
            if use_dur_us > 0:
                extra_audio_tracks.append(
                    {
                        "id": _uid(),
                        "type": "audio",
                        "attribute": 0,
                        "flag": 0,
                        "is_default_name": False,
                        "name": "White Noise Ambience",
                        "segments": [_make_audio_seg(n_mat_id, 0, use_dur_us, ad.noise_volume)],
                    }
                )

        # Track: Engaging Sound Effects (placed at exact timeline timestamps, zero overlap)
        if ad.enable_sfx and ad.sfx_events:
            sfx_segments: list[dict] = []
            sorted_ev = sorted(ad.sfx_events, key=lambda e: e.start)
            for idx, ev in enumerate(sorted_ev):
                if not ev.file_path or not Path(ev.file_path).exists() or ev.volume <= 0.001:
                    continue
                staged_sfx = _stage_media(ev.file_path)
                s_mat_id, s_dur_us = _register_audio_material(staged_sfx, audio_type="sound_effect")
                ev_start_us = _us(ev.start)
                ev_dur_us = min(_us(ev.duration), s_dur_us) if s_dur_us > 0 else _us(ev.duration)
                # Prevent overlap with next SFX on the same CapCut audio track
                if idx + 1 < len(sorted_ev):
                    next_start_us = _us(sorted_ev[idx + 1].start)
                    if ev_start_us + ev_dur_us > next_start_us - 20_000:
                        ev_dur_us = max(50_000, next_start_us - ev_start_us - 20_000)
                if ev_start_us < total_dur_us and ev_dur_us >= 50_000:
                    sfx_segments.append(_make_audio_seg(s_mat_id, ev_start_us, ev_dur_us, ev.volume))

            if sfx_segments:
                extra_audio_tracks.append(
                    {
                        "id": _uid(),
                        "type": "audio",
                        "attribute": 0,
                        "flag": 0,
                        "is_default_name": False,
                        "name": "Sound Effects",
                        "segments": sfx_segments,
                    }
                )

    # --- 3. Japanese Subtitle Track ---
    font_path = plan.subtitle_style.capcut_font_path or detect_capcut_jp_font()
    capcut_y = round(1.0 - 2.0 * float(plan.subtitle_style.position_y_ratio), 4)
    text_segments: list[dict] = []

    for sub in plan.subtitles:
        txt = sub.text.strip()
        if not txt or sub.end <= sub.start:
            continue
        tmat = _build_text_material(
            text=txt,
            style=plan.subtitle_style,
            seg_start_s=sub.start,
            words=sub.words,
            font_path=font_path,
        )
        materials["texts"].append(tmat)

        anim_id = _uid()
        materials["material_animations"].append(
            {"id": anim_id, "type": "sticker_animation", "multi_language_current": "none", "animations": []}
        )

        tseg = _base_segment_fields(
            seg_id=_uid(),
            material_id=tmat["id"],
            target_start_us=_us(sub.start),
            target_dur_us=_us(sub.end - sub.start),
        )
        tseg["source_timerange"] = None
        tseg["clip"]["transform"] = {"x": 0.0, "y": capcut_y}
        tseg["render_index"] = 14000
        tseg["track_render_index"] = 1
        tseg["extra_material_refs"] = [anim_id]
        text_segments.append(tseg)

    tracks = [
        {
            "id": _uid(),
            "type": "video",
            "attribute": 0,
            "flag": 0,
            "is_default_name": True,
            "name": "",
            "segments": video_segments,
        },
        {
            "id": _uid(),
            "type": "audio",
            "attribute": 0,
            "flag": 0,
            "is_default_name": True,
            "name": "",
            "segments": [audio_seg],
        },
        *extra_audio_tracks,
    ]
    if text_segments:
        tracks.append(
            {
                "id": _uid(),
                "type": "text",
                "attribute": 0,
                "flag": 1,
                "is_default_name": True,
                "name": "",
                "segments": text_segments,
            }
        )

    # Separate editable Japanese Hook Title track for the Opening Thumbnail (0.0s -> thumb.duration)
    if thumb and thumb.enabled and thumb_has_editable_title and thumb.title_text.strip():
        hook_style = SubtitleStyle(
            font_family=plan.subtitle_style.font_family,
            capcut_font_path=font_path,
            font_size=14.0 if plan.height > plan.width else 12.0,
            color_hex=thumb.title_color_hex or "#FFE600",
            stroke_color_hex=thumb.stroke_color_hex or "#000000",
            stroke_width=5.0,
            bold=True,
            position_y_ratio=0.40 if thumb.style_preset == "hook_banner" else 0.46,
        )
        hook_mat = _build_text_material(
            text=thumb.title_text.strip(),
            style=hook_style,
            seg_start_s=0.0,
            words=[],
            font_path=font_path,
        )
        hook_mat["type"] = "text"
        materials["texts"].append(hook_mat)
        hook_anim_id = _uid()
        materials["material_animations"].append(
            {"id": hook_anim_id, "type": "sticker_animation", "multi_language_current": "none", "animations": []}
        )
        hook_seg = _base_segment_fields(
            seg_id=_uid(),
            material_id=hook_mat["id"],
            target_start_us=0,
            target_dur_us=_us(thumb.duration),
        )
        hook_seg["source_timerange"] = None
        hook_seg["clip"]["transform"] = {"x": 0.0, "y": round(1.0 - 2.0 * hook_style.position_y_ratio, 4)}
        hook_seg["render_index"] = 14500
        hook_seg["track_render_index"] = 2
        hook_seg["extra_material_refs"] = [hook_anim_id]
        tracks.append(
            {
                "id": _uid(),
                "type": "text",
                "attribute": 0,
                "flag": 1,
                "is_default_name": True,
                "name": "Thumbnail Title",
                "segments": [hook_seg],
            }
        )

    app_ver = detect_capcut_app_version()
    platform_info = {
        "os": "windows",
        "os_version": "10.0.19045",
        "app_id": 359289,
        "app_version": app_ver,
        "app_source": "cc",
        "device_id": "",
        "hard_disk_id": "",
        "mac_address": "",
    }

    draft_content = {
        "id": timeline_uuid,
        "version": 360000,
        "new_version": "183.0.0",
        "name": draft_name,
        "duration": total_dur_us,
        "create_time": now_sec,
        "update_time": now_sec,
        "fps": float(plan.fps or 30.0),
        "is_drop_frame_timecode": False,
        "color_space": -1,
        "config": {
            "adjust_max_index": 1,
            "attachment_info": [],
            "combination_max_index": 1,
            "export_range": None,
            "extract_audio_last_index": 1,
            "lyrics_recognition_id": "",
            "lyrics_sync": True,
            "lyrics_taskinfo": [],
            "maintrack_adsorb": True,
            "material_save_mode": 0,
            "multi_language_current": "none",
            "multi_language_list": [],
            "multi_language_main": "none",
            "multi_language_mode": "none",
            "original_sound_last_index": 1,
            "record_audio_last_index": 1,
            "sticker_max_index": 1,
            "subtitle_keywords_config": None,
            "subtitle_recognition_id": "",
            "subtitle_sync": True,
            "subtitle_taskinfo": [],
            "system_font_list": [],
            "use_float_render": False,
            "video_mute": False,
            "zoom_info_params": None,
        },
        "canvas_config": {
            "ratio": "original",
            "width": int(plan.width),
            "height": int(plan.height),
            "background": None,
        },
        "tracks": tracks,
        "group_container": None,
        "materials": materials,
        "keyframes": {
            "adjusts": [],
            "audios": [],
            "effects": [],
            "filters": [],
            "handwrites": [],
            "stickers": [],
            "texts": [],
            "videos": [],
        },
        "keyframe_graph_list": [],
        "platform": platform_info,
        "last_modified_platform": platform_info,
        "mutable_config": None,
        "cover": None,
        "retouch_cover": None,
        "extra_info": None,
        "relationships": [],
        "mixed_track_mode_on": False,
        "render_index_track_mode_on": True,
        "free_render_index_mode_on": False,
        "static_cover_image_path": "",
        "source": "default",
        "time_marks": None,
    }

    content_str = json.dumps(draft_content, ensure_ascii=False, separators=(",", ":"))

    # Write draft_content.json to BOTH root and Timelines/<uuid>/ (CapCut 9.x multi-timeline format)
    (draft_dir / "draft_content.json").write_text(content_str, encoding="utf-8")
    (draft_dir / "template-2.tmp").write_text(content_str, encoding="utf-8")
    (tl_dir / "draft_content.json").write_text(content_str, encoding="utf-8")
    (tl_dir / "template-2.tmp").write_text(content_str, encoding="utf-8")

    timelines_project = {
        "config": {
            "color_space": -1,
            "mixed_track_mode_on": False,
            "render_index_track_mode_on": True,
            "use_float_render": False,
        },
        "create_time": now_us,
        "id": project_uuid,
        "main_timeline_id": timeline_uuid,
        "timelines": [
            {
                "create_time": now_us,
                "id": timeline_uuid,
                "is_marked_delete": False,
                "name": "Timeline 01",
                "update_time": now_us,
            }
        ],
        "update_time": now_us,
        "version": 0,
    }
    proj_json_str = json.dumps(timelines_project, ensure_ascii=False, separators=(",", ":"))
    (draft_dir / "Timelines" / "project.json").write_text(proj_json_str, encoding="utf-8")
    (draft_dir / "Timelines" / "project.json.bak").write_text(proj_json_str, encoding="utf-8")

    timeline_layout = {
        "dockItems": [
            {
                "dockIndex": 0,
                "ratio": 1,
                "timelineIds": [timeline_uuid],
                "timelineNames": ["Timeline 01"],
            }
        ],
        "layoutOrientation": 1,
    }
    (draft_dir / "timeline_layout.json").write_text(
        json.dumps(timeline_layout, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    (draft_dir / "draft_settings").write_text(
        f"[General]\ndraft_create_time={now_sec}\ndraft_last_edit_time={now_sec}\nreal_edit_seconds=0\nreal_edit_keys=1\n",
        encoding="utf-8",
    )
    (draft_dir / "draft_agency_config.json").write_text(
        json.dumps(
            {
                "is_auto_agency_enabled": False,
                "is_auto_agency_popup": False,
                "is_single_agency_mode": False,
                "marterials": None,
                "use_converter": False,
                "video_resolution": min(plan.width, plan.height),
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    (draft_dir / "draft_biz_config.json").write_text("", encoding="utf-8")
    (draft_dir / "draft_virtual_store.json").write_text(
        json.dumps(
            {
                "draft_materials": [],
                "draft_virtual_store": [
                    {
                        "type": 0,
                        "value": [
                            {
                                "creation_time": 0,
                                "display_name": "",
                                "filter_type": 0,
                                "id": "",
                                "import_time": 0,
                                "import_time_us": 0,
                                "material_color_tag": "",
                                "sort_sub_type": 0,
                                "sort_type": 0,
                                "subdraft_filter_type": 0,
                            }
                        ],
                    },
                    {"type": 1, "value": []},
                    {"type": 2, "value": []},
                ],
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    # Write draft_meta_info.json
    draft_fold_posix = draft_dir.resolve().as_posix()
    draft_root_win = str(capcut_root.resolve())
    draft_meta = {
        "cloud_draft_cover": False,
        "cloud_draft_sync": False,
        "cloud_package_completed_time": "",
        "draft_cloud_capcut_purchase_info": "",
        "draft_cloud_last_action_download": False,
        "draft_cloud_package_type": "",
        "draft_cloud_purchase_info": "",
        "draft_cloud_template_id": "",
        "draft_cloud_tutorial_info": "",
        "draft_cloud_videocut_purchase_info": "",
        "draft_cover": "draft_cover.jpg",
        "draft_deeplink_url": "",
        "draft_enterprise_info": {
            "draft_enterprise_extra": "",
            "draft_enterprise_id": "",
            "draft_enterprise_name": "",
            "enterprise_material": [],
        },
        "draft_fold_path": draft_fold_posix,
        "draft_id": draft_id,
        "draft_is_ae_produce": False,
        "draft_is_ai_packaging_used": False,
        "draft_is_ai_shorts": False,
        "draft_is_ai_translate": False,
        "draft_is_article_video_draft": False,
        "draft_is_cloud_temp_draft": False,
        "draft_is_from_deeplink": "false",
        "draft_is_infinite_canvas_draft": False,
        "draft_is_invisible": False,
        "draft_is_pippit_draft": False,
        "draft_is_web_article_video": False,
        "draft_materials": [
            {"type": 0, "value": meta_media_entries},
            {"type": 1, "value": []},
            {"type": 2, "value": []},
            {"type": 3, "value": []},
            {"type": 6, "value": []},
            {"type": 7, "value": []},
        ],
        "draft_materials_copied_info": [],
        "draft_name": draft_name,
        "draft_need_rename_folder": False,
        "draft_new_version": "",
        "draft_removable_storage_device": "",
        "draft_root_path": draft_root_win,
        "draft_segment_extra_info": [],
        "draft_timeline_materials_size_": total_media_bytes,
        "draft_type": "",
        "draft_web_article_video_enter_from": "",
        "pippit_avatar_url": "",
        "pippit_extra_info": "",
        "pippit_id": "",
        "pippit_user_name": "",
        "tm_draft_cloud_completed": "",
        "tm_draft_cloud_entry_id": -1,
        "tm_draft_cloud_modified": 0,
        "tm_draft_cloud_parent_entry_id": -1,
        "tm_draft_cloud_space_id": -1,
        "tm_draft_cloud_user_id": -1,
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_draft_removed": 0,
        "tm_duration": total_dur_us,
    }
    (draft_dir / "draft_meta_info.json").write_text(
        json.dumps(draft_meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # Register safely in CapCut's root_meta_info.json so CapCut Pro shows the draft immediately
    if register_in_capcut and is_real_capcut_root:
        _register_in_root_meta(
            capcut_root=capcut_root,
            draft_dir=draft_dir,
            draft_name=draft_name,
            draft_id=draft_id,
            total_media_bytes=total_media_bytes,
            now_us=now_us,
            total_dur_us=total_dur_us,
        )

    return draft_dir.resolve()


def _register_in_root_meta(
    capcut_root: Path,
    draft_dir: Path,
    draft_name: str,
    draft_id: str,
    total_media_bytes: int,
    now_us: int,
    total_dur_us: int,
) -> None:
    root_meta_path = capcut_root / "root_meta_info.json"
    if not root_meta_path.exists():
        return
    try:
        raw_text = root_meta_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception:
        return

    # Save one-time backup before modifying CapCut's index
    bak = capcut_root / "root_meta_info.json.autoedit.bak"
    if not bak.exists():
        try:
            bak.write_text(raw_text, encoding="utf-8")
        except Exception:
            pass

    draft_fold_posix = draft_dir.resolve().as_posix()
    entry = {
        "cloud_draft_cover": False,
        "cloud_draft_sync": False,
        "draft_cloud_last_action_download": False,
        "draft_cloud_purchase_info": "",
        "draft_cloud_template_id": "",
        "draft_cloud_tutorial_info": "",
        "draft_cloud_videocut_purchase_info": "",
        "draft_cover": f"{draft_fold_posix}\\draft_cover.jpg",
        "draft_fold_path": draft_fold_posix,
        "draft_id": draft_id,
        "draft_is_ai_shorts": False,
        "draft_is_cloud_temp_draft": False,
        "draft_is_infinite_canvas_draft": False,
        "draft_is_invisible": False,
        "draft_is_pippit_draft": False,
        "draft_is_web_article_video": False,
        "draft_json_file": f"{draft_fold_posix}\\draft_content.json",
        "draft_name": draft_name,
        "draft_new_version": "",
        "draft_root_path": capcut_root.resolve().as_posix(),
        "draft_timeline_materials_size": total_media_bytes,
        "draft_type": "",
        "draft_web_article_video_enter_from": "",
        "pippit_avatar_url": "",
        "pippit_extra_info": "",
        "pippit_id": "",
        "pippit_user_name": "",
        "streaming_edit_draft_ready": True,
        "tm_draft_cloud_completed": "",
        "tm_draft_cloud_entry_id": -1,
        "tm_draft_cloud_modified": 0,
        "tm_draft_cloud_parent_entry_id": -1,
        "tm_draft_cloud_space_id": -1,
        "tm_draft_cloud_user_id": -1,
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_draft_removed": 0,
        "tm_duration": total_dur_us,
    }

    store = data.get("all_draft_store")
    if isinstance(store, list):
        # Remove any stale entry with same fold path and insert at top
        store = [x for x in store if x.get("draft_fold_path") != draft_fold_posix]
        store.insert(0, entry)
        data["all_draft_store"] = store
        data["draft_ids"] = max(int(data.get("draft_ids") or 0) + 1, len(store))
        tmp_path = root_meta_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_path, root_meta_path)
