"""FastAPI REST API & Background Job Runner for AutoEdit Studio."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import traceback
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .asr_japanese import export_srt, parse_srt, rechunk_subtitles, transcribe_japanese_audio
from .capcut_exporter import export_to_capcut_draft
from .config import (
    DATA_DIR,
    DEFAULT_MAX_CLIP_SECONDS,
    DEFAULT_MIN_CLIP_SECONDS,
    FRONTEND_DIR,
    HARD_MAX_CLIP_SECONDS,
    JOBS_DIR,
    OUTPUTS_DIR,
    UPLOADS_DIR,
    detect_capcut_app_version,
    detect_capcut_drafts_dir,
    detect_capcut_exe,
    detect_capcut_jp_font,
    detect_windows_jp_font_name,
    is_frozen,
    resolve_ffmpeg_binaries,
)
from .ffmpeg_renderer import render_plan_to_mp4
from .media_utils import probe_media
from .models import OpeningThumbnailConfig, StyleTemplate, SubtitleEntry, SubtitleStyle, TimelinePlan
from .smart_cutter import assemble_clips_under_8s
from .sound_designer import build_audio_design_for_plan, synthesize_noise_bed, synthesize_sfx
from .thumbnail_builder import extract_best_thumbnail_frame, render_opening_thumbnail_assets
from .style_learner import (
    delete_template,
    ensure_default_template,
    learn_from_capcut_draft,
    learn_from_video,
    list_local_capcut_drafts,
    list_templates,
    load_template,
    save_template,
)
from .updater import (
    check_for_updates,
    get_update_status,
    save_updater_settings,
    start_background_startup_check,
    start_download_and_apply,
)
from .version import APP_VERSION, GITHUB_REPO


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    ensure_default_template()
    start_background_startup_check()
    yield


app = FastAPI(
    title="AutoEdit Studio — Học Mẫu Gốc • Sub Nhật • <8s • CapCut Pro",
    version=APP_VERSION,
    lifespan=_lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")

# In-memory live progress store for running jobs
JOB_PROGRESS: dict[str, dict] = {}
JOB_LOCK = threading.Lock()


def _set_job_progress(job_id: str, state: str, percent: int, message: str, error: Optional[str] = None):
    with JOB_LOCK:
        JOB_PROGRESS[job_id] = {
            "job_id": job_id,
            "state": state,
            "percent": percent,
            "message": message,
            "error": error,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }


def _plan_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def _save_plan(plan: TimelinePlan) -> None:
    _plan_path(plan.job_id).write_text(plan.model_dump_json(indent=2), encoding="utf-8")


def _load_plan(job_id: str) -> TimelinePlan:
    p = _plan_path(job_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy job '{job_id}'.")
    return TimelinePlan.model_validate_json(p.read_text(encoding="utf-8"))


async def _save_upload(upload: UploadFile, subdir: Path) -> Path:
    subdir.mkdir(parents=True, exist_ok=True)
    orig = Path(upload.filename or "file.bin").name
    safe = "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in orig).strip() or "media.bin"
    dest = subdir / f"{uuid.uuid4().hex[:6]}_{safe}"
    with dest.open("wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return dest


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if not index.exists():
        return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)
    return HTMLResponse(index.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status():
    capcut_dir = detect_capcut_drafts_dir()
    capcut_exe = detect_capcut_exe()
    try:
        ff, fp = resolve_ffmpeg_binaries()
        ffmpeg_ok = bool(ff)
    except Exception:
        ff, fp, ffmpeg_ok = "", "", False

    return {
        "app_version": APP_VERSION,
        "is_frozen": is_frozen(),
        "github_repo": GITHUB_REPO,
        "capcut_detected": capcut_dir is not None,
        "capcut_drafts_dir": str(capcut_dir) if capcut_dir else None,
        "capcut_exe": str(capcut_exe) if capcut_exe else None,
        "capcut_version": detect_capcut_app_version(),
        "capcut_jp_font": detect_capcut_jp_font(),
        "windows_jp_font": detect_windows_jp_font_name(),
        "ffmpeg_ok": ffmpeg_ok,
        "ffmpeg_path": ff,
        "ffprobe_ok": bool(fp),
        "hard_max_clip_seconds": HARD_MAX_CLIP_SECONDS,
    }


# ---------------- Auto-Updater (GitHub Releases) ----------------

@app.get("/api/update/status")
def api_update_status():
    return get_update_status()


@app.post("/api/update/check")
def api_update_check():
    return check_for_updates(trigger_auto_install=False)


@app.post("/api/update/apply")
def api_update_apply():
    st = get_update_status()
    if not st.get("asset_url"):
        st = check_for_updates(trigger_auto_install=False)
    if not st.get("update_available"):
        return st
    return start_download_and_apply()


class UpdateSettingsRequest(BaseModel):
    auto_check: Optional[bool] = None
    auto_install: Optional[bool] = None


@app.put("/api/update/settings")
def api_update_settings(req: UpdateSettingsRequest):
    return save_updater_settings(auto_check=req.auto_check, auto_install=req.auto_install)


# ---------------- Audio & SFX Preview ----------------

@app.get("/api/audio/preview/noise/{noise_type}")
def api_preview_noise(noise_type: str):
    allowed = ("soft_white", "pink_warm", "soft_rain", "vinyl_crackle")
    if noise_type not in allowed:
        raise HTTPException(status_code=400, detail="Loại tiếng ồn nền không hợp lệ.")
    preview_dir = OUTPUTS_DIR / "_preview_audio"
    wav_path = preview_dir / f"preview_noise_{noise_type}.wav"
    if not wav_path.exists():
        synthesize_noise_bed(4.0, noise_type=noise_type, output_path=wav_path)
    return FileResponse(wav_path, media_type="audio/wav")


@app.get("/api/audio/preview/sfx/{sfx_type}")
def api_preview_sfx(sfx_type: str):
    allowed = ("intro_boom", "whoosh", "whoosh_soft", "pop", "chime", "riser")
    if sfx_type not in allowed:
        raise HTTPException(status_code=400, detail="Loại SFX không hợp lệ.")
    preview_dir = OUTPUTS_DIR / "_preview_audio"
    wav_path = preview_dir / f"preview_sfx_{sfx_type}.wav"
    if not wav_path.exists():
        synthesize_sfx(sfx_type, output_path=wav_path)
    return FileResponse(wav_path, media_type="audio/wav")


# ---------------- Templates ("Học theo mẫu gốc") ----------------

@app.get("/api/templates")
def api_list_templates():
    ensure_default_template()
    return [t.model_dump() for t in list_templates()]


@app.post("/api/templates/learn-video")
async def api_learn_video(
    file: UploadFile = File(...),
    name: str = Form(""),
):
    saved = await _save_upload(file, UPLOADS_DIR / "references")
    try:
        tpl = learn_from_video(saved, name=name or Path(file.filename or saved.name).stem)
        return tpl.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/capcut/drafts")
def api_list_capcut_drafts():
    return list_local_capcut_drafts()


class CapCutImportRequest(BaseModel):
    draft_name: str
    custom_name: Optional[str] = None


@app.post("/api/templates/import-capcut")
def api_import_capcut_template(req: CapCutImportRequest):
    try:
        tpl = learn_from_capcut_draft(req.draft_name, custom_name=req.custom_name)
        return tpl.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/api/templates/{template_id}")
def api_update_template(template_id: str, tpl: StyleTemplate):
    if tpl.id != template_id:
        tpl.id = template_id
    save_template(tpl)
    return tpl.model_dump()


@app.delete("/api/templates/{template_id}")
def api_delete_template(template_id: str):
    if not delete_template(template_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy mẫu để xóa.")
    return {"ok": True}


# ---------------- Auto Edit Jobs ----------------

def _run_build_job(
    job_id: str,
    project_name: str,
    template: StyleTemplate,
    audio_path: Path,
    audio_orig_name: str,
    source_paths: list[Path],
    srt_path_in: Optional[Path],
    max_clip_seconds: float,
    min_clip_seconds: float,
    whisper_model: str,
    enable_subtitles: bool,
    align_to_subtitles: bool,
    auto_export_capcut: bool,
    auto_render_mp4: bool,
    fill_canvas_cover: bool,
    remove_source_subtitles: bool,
    remove_black_bars: bool,
    min_bottom_sub_crop: float,
    extra_top_crop: float,
    trim_intro_seconds: float,
    trim_outro_seconds: float,
    skip_static_excess: bool,
    enable_opening_thumbnail: bool,
    thumbnail_path_in: Optional[Path],
    thumbnail_duration: float,
    thumbnail_title: str,
    thumbnail_style: str,
    thumbnail_color: str,
    enable_white_noise: bool,
    noise_type: str,
    noise_volume: float,
    enable_sfx: bool,
    sfx_volume: float,
    sfx_on_intro: bool,
    sfx_on_cuts: bool,
    sfx_on_sub_emphasis: bool,
    sfx_min_gap_seconds: float,
    sub_max_chars_per_line: int,
    sub_max_lines: int,
    sub_max_duration: float,
):
    try:
        _set_job_progress(job_id, "running", 8, "Đang đọc thông số file MP3...")
        audio_info = probe_media(audio_path)
        if audio_info.duration <= 0.2:
            raise RuntimeError("File âm thanh MP3 không hợp lệ hoặc độ dài bằng 0.")

        # Apply user's chosen subtitle length settings to a job-local copy of subtitle style
        job_sub_style = template.subtitle_style.model_copy(
            update={
                "max_chars_per_line": max(5, min(42, int(sub_max_chars_per_line))),
                "max_lines": 1 if int(sub_max_lines) <= 1 else 2,
                "max_cue_duration": max(1.0, min(8.0, float(sub_max_duration))),
            }
        )

        # 1. Japanese Subtitles (Whisper ASR or imported SRT)
        subtitles: list[SubtitleEntry] = []
        if enable_subtitles:
            if srt_path_in and srt_path_in.exists():
                _set_job_progress(job_id, "running", 22, "Đang đọc & chia độ dài file phụ đề tiếng Nhật (.srt)...")
                raw_subs = parse_srt(srt_path_in.read_text(encoding="utf-8-sig", errors="replace"))
                subtitles = rechunk_subtitles(
                    raw_subs,
                    max_chars_per_line=job_sub_style.max_chars_per_line,
                    max_lines=job_sub_style.max_lines,
                    max_cue_duration=job_sub_style.max_cue_duration,
                )
            else:
                def _asr_cb(msg: str):
                    _set_job_progress(job_id, "running", 26, msg)

                subtitles = transcribe_japanese_audio(
                    audio_path=audio_path,
                    model_size=whisper_model,
                    max_chars_per_line=job_sub_style.max_chars_per_line,
                    max_lines=job_sub_style.max_lines,
                    max_cue_duration=job_sub_style.max_cue_duration,
                    progress_cb=_asr_cb,
                )

        # Save SRT output
        srt_out_path: Optional[Path] = None
        if subtitles:
            srt_out_path = export_srt(subtitles, OUTPUTS_DIR / f"{job_id}_ja.srt")

        # Determine opening thumbnail duration (kept sensible relative to audio duration)
        thumb_dur = 0.0
        if enable_opening_thumbnail and audio_info.duration > 2.0:
            thumb_dur = round(max(0.4, min(3.5, thumbnail_duration, audio_info.duration * 0.25)), 2)

        # 2. Smart <8s Cutter + Excess Trimmer + Original Hardsub Cropper + Strict Anti-Repetition
        _set_job_progress(
            job_id,
            "running",
            52,
            f"Đang lọc phần thừa, bỏ sub gốc & ghép {len(source_paths)} source ít lặp cảnh (< {max_clip_seconds:.1f}s)...",
        )
        clips, warnings, clean_notes, crop_map, repeated_count = assemble_clips_under_8s(
            source_paths=source_paths,
            total_duration=audio_info.duration,
            template=template,
            max_clip_seconds=max_clip_seconds,
            min_clip_seconds=min_clip_seconds,
            subtitles=subtitles,
            align_to_subtitles=align_to_subtitles,
            remove_black_bars=remove_black_bars,
            remove_source_subtitles=remove_source_subtitles,
            min_bottom_sub_crop=min_bottom_sub_crop,
            extra_top_crop=extra_top_crop,
            trim_intro_seconds=trim_intro_seconds,
            trim_outro_seconds=trim_outro_seconds,
            skip_static_excess=skip_static_excess,
            timeline_start_offset=thumb_dur,
        )

        # 2b. Build Opening Thumbnail ("Thumbnail mở đầu như clip gốc")
        opening_thumb_cfg: Optional[OpeningThumbnailConfig] = None
        if thumb_dur >= 0.3:
            _set_job_progress(job_id, "running", 64, "Đang tạo Thumbnail mở đầu theo phong cách clip gốc...")
            thumb_dir = OUTPUTS_DIR / f"{job_id}_thumb"
            auto_title = thumbnail_title.strip()
            if not auto_title and thumbnail_style != "clean_image":
                if subtitles:
                    auto_title = subtitles[0].text.replace("\n", "")
                else:
                    auto_title = project_name

            fallback_frame = None
            if not (thumbnail_path_in and thumbnail_path_in.exists()):
                fallback_frame = extract_best_thumbnail_frame(
                    source_paths=source_paths,
                    crop_map=crop_map,
                    output_path=thumb_dir / "auto_best_frame.jpg",
                )

            style_val = thumbnail_style if thumbnail_style in ("hook_banner", "cinema_center", "clean_image") else "hook_banner"
            opening_thumb_cfg = OpeningThumbnailConfig(
                enabled=True,
                duration=thumb_dur,
                source_image_path=str(thumbnail_path_in.resolve()) if (thumbnail_path_in and thumbnail_path_in.exists()) else (str(fallback_frame) if fallback_frame else None),
                title_text=auto_title,
                title_color_hex=thumbnail_color or "#FFE600",
                style_preset=style_val,  # type: ignore[arg-type]
            )
            opening_thumb_cfg = render_opening_thumbnail_assets(
                config=opening_thumb_cfg,
                width=template.width,
                height=template.height,
                out_dir=thumb_dir,
                fallback_frame_path=fallback_frame,
            )

        # 2c. Build Sound Design (Subtle Background White Noise + Engaging SFX)
        audio_design_cfg = None
        if enable_white_noise or enable_sfx:
            _set_job_progress(job_id, "running", 68, "Đang tạo nền tiếng ồn trắng êm & đặt hiệu ứng âm thanh (SFX)...")
            audio_design_cfg = build_audio_design_for_plan(
                audio_duration=audio_info.duration,
                clips=clips,
                subtitles=subtitles,
                opening_thumbnail=opening_thumb_cfg,
                out_dir=OUTPUTS_DIR / f"{job_id}_audio",
                enable_white_noise=enable_white_noise,
                noise_type=noise_type,
                noise_volume=noise_volume,
                enable_sfx=enable_sfx,
                sfx_volume=sfx_volume,
                sfx_on_intro=sfx_on_intro,
                sfx_on_cuts=sfx_on_cuts,
                sfx_on_sub_emphasis=sfx_on_sub_emphasis,
                sfx_min_gap_seconds=sfx_min_gap_seconds,
            )

        plan = TimelinePlan(
            job_id=job_id,
            project_name=project_name,
            template_id=template.id,
            template_name=template.name,
            width=template.width,
            height=template.height,
            fps=template.fps,
            audio_path=str(audio_path.resolve()),
            audio_name=audio_orig_name,
            audio_duration=audio_info.duration,
            max_clip_seconds=min(max_clip_seconds, HARD_MAX_CLIP_SECONDS),
            opening_thumbnail=opening_thumb_cfg,
            audio_design=audio_design_cfg,
            clips=clips,
            subtitles=subtitles,
            subtitle_style=job_sub_style,
            transition_style=template.transition_style,
            transition_duration=template.transition_duration,
            created_at=datetime.now().isoformat(timespec="seconds"),
            srt_path=str(srt_out_path.resolve()) if srt_out_path else None,
            status="ready",
            warnings=warnings,
            clean_notes=clean_notes,
            repeated_clips_count=repeated_count,
        )
        _save_plan(plan)

        # 3. Export to CapCut Pro if enabled
        if auto_export_capcut:
            _set_job_progress(job_id, "running", 72, "Đang cắt sạch viền/sub gốc & xuất dự án sang CapCut Pro...")
            draft_dir = export_to_capcut_draft(
                plan=plan,
                copy_media=True,
                fill_canvas_cover=fill_canvas_cover,
                register_in_capcut=True,
            )
            plan.capcut_draft_path = str(draft_dir)
            _save_plan(plan)

        # 4. Render MP4 via FFmpeg if enabled
        if auto_render_mp4:
            def _ff_cb(msg: str, pct: int):
                mapped = 78 + int((pct / 100.0) * 20)
                _set_job_progress(job_id, "running", min(99, mapped), msg)

            mp4_path = render_plan_to_mp4(plan, burn_subtitles=enable_subtitles, progress_cb=_ff_cb)
            plan.rendered_mp4_path = str(mp4_path)
            _save_plan(plan)

        _set_job_progress(
            job_id,
            "completed",
            100,
            f"Hoàn tất! Đã dựng {len(clips)} đoạn (<8s) + {len(subtitles)} câu sub tiếng Nhật.",
        )
    except Exception as exc:
        traceback.print_exc()
        _set_job_progress(job_id, "failed", 100, f"Lỗi: {exc}", error=str(exc))


@app.post("/api/jobs/build")
async def api_build_job(
    template_id: str = Form(...),
    project_name: str = Form("AutoEdit_JP"),
    audio_file: UploadFile = File(...),
    source_files: list[UploadFile] = File(...),
    srt_file: Optional[UploadFile] = File(None),
    thumbnail_file: Optional[UploadFile] = File(None),
    max_clip_seconds: float = Form(DEFAULT_MAX_CLIP_SECONDS),
    min_clip_seconds: float = Form(DEFAULT_MIN_CLIP_SECONDS),
    whisper_model: str = Form("small"),
    enable_subtitles: bool = Form(True),
    align_to_subtitles: bool = Form(True),
    auto_export_capcut: bool = Form(True),
    auto_render_mp4: bool = Form(False),
    fill_canvas_cover: bool = Form(True),
    remove_source_subtitles: bool = Form(True),
    remove_black_bars: bool = Form(True),
    min_bottom_sub_crop_pct: float = Form(14.0),
    extra_top_crop_pct: float = Form(0.0),
    trim_intro_seconds: float = Form(1.5),
    trim_outro_seconds: float = Form(2.0),
    skip_static_excess: bool = Form(True),
    enable_opening_thumbnail: bool = Form(True),
    thumbnail_duration: float = Form(1.2),
    thumbnail_title: str = Form(""),
    thumbnail_style: str = Form("hook_banner"),
    thumbnail_color: str = Form("#FFE600"),
    enable_white_noise: bool = Form(True),
    noise_type: str = Form("soft_white"),
    noise_volume_pct: float = Form(8.0),
    enable_sfx: bool = Form(True),
    sfx_volume_pct: float = Form(45.0),
    sfx_on_intro: bool = Form(True),
    sfx_on_cuts: bool = Form(True),
    sfx_on_sub_emphasis: bool = Form(True),
    sfx_min_gap_seconds: float = Form(2.8),
    sub_max_chars_per_line: int = Form(14),
    sub_max_lines: int = Form(2),
    sub_max_duration: float = Form(3.8),
):
    try:
        template = load_template(template_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not source_files:
        raise HTTPException(status_code=400, detail="Hãy tải lên ít nhất 1 video source.")

    # Hard enforce < 8.0s invariant
    clamped_max = min(float(max_clip_seconds), HARD_MAX_CLIP_SECONDS)
    if clamped_max <= 0.5:
        clamped_max = DEFAULT_MAX_CLIP_SECONDS
    clamped_min = max(0.5, min(float(min_clip_seconds), clamped_max - 0.4))

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job_upload_dir = UPLOADS_DIR / job_id

    audio_saved = await _save_upload(audio_file, job_upload_dir)
    source_saved = [await _save_upload(sf, job_upload_dir) for sf in source_files]
    srt_saved = await _save_upload(srt_file, job_upload_dir) if srt_file and srt_file.filename else None
    thumb_saved = await _save_upload(thumbnail_file, job_upload_dir) if thumbnail_file and thumbnail_file.filename else None

    _set_job_progress(job_id, "running", 2, "Đã nhận file đầu vào, đang khởi động pipeline dựng tự động...")

    t = threading.Thread(
        target=_run_build_job,
        kwargs={
            "job_id": job_id,
            "project_name": project_name.strip() or f"AutoEdit_{job_id[-4:]}",
            "template": template,
            "audio_path": audio_saved,
            "audio_orig_name": audio_file.filename or audio_saved.name,
            "source_paths": source_saved,
            "srt_path_in": srt_saved,
            "max_clip_seconds": clamped_max,
            "min_clip_seconds": clamped_min,
            "whisper_model": whisper_model,
            "enable_subtitles": enable_subtitles,
            "align_to_subtitles": align_to_subtitles,
            "auto_export_capcut": auto_export_capcut,
            "auto_render_mp4": auto_render_mp4,
            "fill_canvas_cover": fill_canvas_cover,
            "remove_source_subtitles": remove_source_subtitles,
            "remove_black_bars": remove_black_bars,
            "min_bottom_sub_crop": max(0.0, min(0.35, float(min_bottom_sub_crop_pct) / 100.0)),
            "extra_top_crop": max(0.0, min(0.30, float(extra_top_crop_pct) / 100.0)),
            "trim_intro_seconds": max(0.0, float(trim_intro_seconds)),
            "trim_outro_seconds": max(0.0, float(trim_outro_seconds)),
            "skip_static_excess": skip_static_excess,
            "enable_opening_thumbnail": enable_opening_thumbnail,
            "thumbnail_path_in": thumb_saved,
            "thumbnail_duration": float(thumbnail_duration),
            "thumbnail_title": thumbnail_title,
            "thumbnail_style": thumbnail_style,
            "thumbnail_color": thumbnail_color,
            "enable_white_noise": enable_white_noise,
            "noise_type": noise_type,
            "noise_volume": max(0.0, min(0.40, float(noise_volume_pct) / 100.0)),
            "enable_sfx": enable_sfx,
            "sfx_volume": max(0.0, min(1.2, float(sfx_volume_pct) / 100.0)),
            "sfx_on_intro": sfx_on_intro,
            "sfx_on_cuts": sfx_on_cuts,
            "sfx_on_sub_emphasis": sfx_on_sub_emphasis,
            "sfx_min_gap_seconds": max(1.0, float(sfx_min_gap_seconds)),
            "sub_max_chars_per_line": max(5, min(42, int(sub_max_chars_per_line))),
            "sub_max_lines": 1 if int(sub_max_lines) <= 1 else 2,
            "sub_max_duration": max(1.0, min(8.0, float(sub_max_duration))),
        },
        daemon=True,
    )
    t.start()
    return {"job_id": job_id, "state": "running"}


@app.get("/api/jobs")
def api_list_jobs():
    items = []
    for p in sorted(JOBS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            plan = TimelinePlan.model_validate_json(p.read_text(encoding="utf-8"))
            max_dur = max((c.source_duration for c in plan.clips), default=0.0)
            items.append(
                {
                    "job_id": plan.job_id,
                    "project_name": plan.project_name,
                    "template_name": plan.template_name,
                    "created_at": plan.created_at,
                    "audio_name": plan.audio_name,
                    "audio_duration": plan.audio_duration,
                    "width": plan.width,
                    "height": plan.height,
                    "clip_count": len(plan.clips),
                    "max_clip_duration": max_dur,
                    "subtitle_count": len(plan.subtitles),
                    "capcut_draft_path": plan.capcut_draft_path,
                    "rendered_mp4_path": plan.rendered_mp4_path,
                    "srt_path": plan.srt_path,
                }
            )
        except Exception:
            continue
    return items


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    prog = JOB_PROGRESS.get(job_id)
    plan_file = _plan_path(job_id)
    plan_data = None
    if plan_file.exists():
        plan_data = TimelinePlan.model_validate_json(plan_file.read_text(encoding="utf-8")).model_dump()
    if not prog and not plan_data:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy job '{job_id}'.")
    return {
        "progress": prog or {"job_id": job_id, "state": "completed", "percent": 100, "message": "Sẵn sàng"},
        "plan": plan_data,
    }


class UpdatePlanRequest(BaseModel):
    project_name: Optional[str] = None
    subtitles: Optional[list[SubtitleEntry]] = None
    subtitle_style: Optional[SubtitleStyle] = None
    crop_bottom_pct: Optional[float] = None
    crop_top_pct: Optional[float] = None
    thumbnail_title: Optional[str] = None
    thumbnail_style: Optional[str] = None
    thumbnail_color: Optional[str] = None
    thumbnail_enabled: Optional[bool] = None
    enable_white_noise: Optional[bool] = None
    noise_type: Optional[str] = None
    noise_volume_pct: Optional[float] = None
    enable_sfx: Optional[bool] = None
    sfx_volume_pct: Optional[float] = None


@app.put("/api/jobs/{job_id}/plan")
def api_update_plan(job_id: str, req: UpdatePlanRequest):
    plan = _load_plan(job_id)
    if req.project_name is not None and req.project_name.strip():
        plan.project_name = req.project_name.strip()
    if req.subtitles is not None:
        plan.subtitles = req.subtitles
        srt_path = export_srt(plan.subtitles, OUTPUTS_DIR / f"{job_id}_ja.srt")
        plan.srt_path = str(srt_path.resolve())
    if req.subtitle_style is not None:
        plan.subtitle_style = req.subtitle_style
    if req.crop_bottom_pct is not None or req.crop_top_pct is not None:
        for c in plan.clips:
            if req.crop_bottom_pct is not None:
                c.crop_bottom = round(max(0.0, min(0.40, req.crop_bottom_pct / 100.0)), 4)
            if req.crop_top_pct is not None:
                c.crop_top = round(max(0.0, min(0.32, req.crop_top_pct / 100.0)), 4)
    if plan.opening_thumbnail is not None and any(
        v is not None for v in (req.thumbnail_title, req.thumbnail_style, req.thumbnail_color, req.thumbnail_enabled)
    ):
        if req.thumbnail_enabled is not None:
            plan.opening_thumbnail.enabled = req.thumbnail_enabled
        if req.thumbnail_title is not None:
            plan.opening_thumbnail.title_text = req.thumbnail_title.strip()
        if req.thumbnail_style in ("hook_banner", "cinema_center", "clean_image"):
            plan.opening_thumbnail.style_preset = req.thumbnail_style  # type: ignore[assignment]
        if req.thumbnail_color:
            plan.opening_thumbnail.title_color_hex = req.thumbnail_color
        plan.opening_thumbnail = render_opening_thumbnail_assets(
            config=plan.opening_thumbnail,
            width=plan.width,
            height=plan.height,
            out_dir=OUTPUTS_DIR / f"{job_id}_thumb",
        )
    if any(
        v is not None
        for v in (req.enable_white_noise, req.noise_type, req.noise_volume_pct, req.enable_sfx, req.sfx_volume_pct)
    ):
        cur = plan.audio_design
        plan.audio_design = build_audio_design_for_plan(
            audio_duration=plan.audio_duration,
            clips=plan.clips,
            subtitles=plan.subtitles,
            opening_thumbnail=plan.opening_thumbnail,
            out_dir=OUTPUTS_DIR / f"{job_id}_audio",
            enable_white_noise=req.enable_white_noise if req.enable_white_noise is not None else (cur.enable_white_noise if cur else True),
            noise_type=req.noise_type or (cur.noise_type if cur else "soft_white"),
            noise_volume=(req.noise_volume_pct / 100.0) if req.noise_volume_pct is not None else (cur.noise_volume if cur else 0.08),
            enable_sfx=req.enable_sfx if req.enable_sfx is not None else (cur.enable_sfx if cur else True),
            sfx_volume=(req.sfx_volume_pct / 100.0) if req.sfx_volume_pct is not None else (cur.sfx_volume if cur else 0.45),
            sfx_on_intro=cur.sfx_on_intro if cur else True,
            sfx_on_cuts=cur.sfx_on_cuts if cur else True,
            sfx_on_sub_emphasis=cur.sfx_on_sub_emphasis if cur else True,
            sfx_min_gap_seconds=cur.sfx_min_gap_seconds if cur else 2.8,
        )
    _save_plan(plan)
    return plan.model_dump()


@app.get("/api/jobs/{job_id}/thumbnail")
def api_get_job_thumbnail(job_id: str):
    plan = _load_plan(job_id)
    thumb = plan.opening_thumbnail
    if not thumb:
        raise HTTPException(status_code=404, detail="Dự án chưa có thumbnail mở đầu.")
    img = thumb.card_image_path or thumb.bg_image_path
    if not img or not Path(img).exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file ảnh thumbnail.")
    return FileResponse(img, media_type="image/jpeg")


class RechunkSubtitlesRequest(BaseModel):
    max_chars_per_line: int = 14
    max_lines: int = 2
    max_cue_duration: float = 3.8


@app.post("/api/jobs/{job_id}/rechunk-subtitles")
def api_rechunk_subtitles(job_id: str, req: RechunkSubtitlesRequest):
    plan = _load_plan(job_id)
    safe_chars = max(5, min(42, int(req.max_chars_per_line)))
    safe_lines = 1 if int(req.max_lines) <= 1 else 2
    safe_dur = max(1.0, min(8.0, float(req.max_cue_duration)))

    plan.subtitles = rechunk_subtitles(
        plan.subtitles,
        max_chars_per_line=safe_chars,
        max_lines=safe_lines,
        max_cue_duration=safe_dur,
    )
    plan.subtitle_style.max_chars_per_line = safe_chars
    plan.subtitle_style.max_lines = safe_lines
    plan.subtitle_style.max_cue_duration = safe_dur
    if plan.subtitles:
        srt_path = export_srt(plan.subtitles, OUTPUTS_DIR / f"{job_id}_ja.srt")
        plan.srt_path = str(srt_path.resolve())
    _save_plan(plan)
    return plan.model_dump()


class ExportCapCutRequest(BaseModel):
    fill_canvas_cover: bool = True
    copy_media: bool = True


@app.post("/api/jobs/{job_id}/export-capcut")
def api_export_capcut(job_id: str, req: ExportCapCutRequest = ExportCapCutRequest()):
    plan = _load_plan(job_id)
    try:
        draft_dir = export_to_capcut_draft(
            plan=plan,
            copy_media=req.copy_media,
            fill_canvas_cover=req.fill_canvas_cover,
            register_in_capcut=True,
        )
        plan.capcut_draft_path = str(draft_dir)
        _save_plan(plan)
        return {"ok": True, "capcut_draft_path": str(draft_dir)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class RenderMp4Request(BaseModel):
    burn_subtitles: bool = True


@app.post("/api/jobs/{job_id}/render-mp4")
def api_render_mp4(job_id: str, req: RenderMp4Request = RenderMp4Request()):
    plan = _load_plan(job_id)
    _set_job_progress(job_id, "running", 5, "Đang chuẩn bị render MP4 bằng FFmpeg...")

    def _worker():
        try:
            def _cb(msg: str, pct: int):
                _set_job_progress(job_id, "running", pct, msg)

            out = render_plan_to_mp4(plan, burn_subtitles=req.burn_subtitles, progress_cb=_cb)
            plan.rendered_mp4_path = str(out)
            _save_plan(plan)
            _set_job_progress(job_id, "completed", 100, "Render MP4 hoàn tất!")
        except Exception as exc:
            traceback.print_exc()
            _set_job_progress(job_id, "failed", 100, f"Lỗi render: {exc}", error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"ok": True, "job_id": job_id, "state": "running"}


@app.get("/api/jobs/{job_id}/download/mp4")
def api_download_mp4(job_id: str):
    plan = _load_plan(job_id)
    if not plan.rendered_mp4_path or not Path(plan.rendered_mp4_path).exists():
        raise HTTPException(status_code=404, detail="Chưa render file MP4 cho dự án này.")
    return FileResponse(
        plan.rendered_mp4_path,
        media_type="video/mp4",
        filename=f"{plan.project_name}.mp4",
    )


@app.get("/api/jobs/{job_id}/download/srt")
def api_download_srt(job_id: str):
    plan = _load_plan(job_id)
    if not plan.srt_path or not Path(plan.srt_path).exists():
        if plan.subtitles:
            srt = export_srt(plan.subtitles, OUTPUTS_DIR / f"{job_id}_ja.srt")
            plan.srt_path = str(srt.resolve())
            _save_plan(plan)
        else:
            raise HTTPException(status_code=404, detail="Dự án này chưa có phụ đề tiếng Nhật.")
    return FileResponse(
        plan.srt_path,
        media_type="text/plain; charset=utf-8",
        filename=f"{plan.project_name}_ja.srt",
    )


@app.delete("/api/jobs/{job_id}")
def api_delete_job(job_id: str):
    p = _plan_path(job_id)
    if p.exists():
        p.unlink()
    upload_dir = UPLOADS_DIR / job_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
    return {"ok": True}


# ---------------- Desktop Helpers ----------------

@app.post("/api/capcut/launch")
def api_launch_capcut():
    exe = detect_capcut_exe()
    if not exe:
        raise HTTPException(status_code=404, detail="Không tìm thấy CapCut.exe trên máy.")
    subprocess.Popen([str(exe)], close_fds=True)
    return {"ok": True, "exe": str(exe)}


class OpenFolderRequest(BaseModel):
    path: str


@app.post("/api/open-folder")
def api_open_folder(req: OpenFolderRequest):
    p = Path(req.path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Đường dẫn không tồn tại.")
    target = p if p.is_dir() else p.parent
    if os.name == "nt":
        os.startfile(str(target))  # type: ignore[attr-defined]
    return {"ok": True}
