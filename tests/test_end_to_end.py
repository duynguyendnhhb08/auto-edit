"""End-to-end verification suite for AutoEdit Studio."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.asr_japanese import export_srt, parse_srt, rechunk_subtitles, wrap_japanese_text
from backend.capcut_exporter import export_to_capcut_draft
from backend.config import resolve_ffmpeg_binaries
from backend.ffmpeg_renderer import render_plan_to_mp4
from backend.media_utils import probe_media
from backend.models import OpeningThumbnailConfig, SubtitleEntry, SubtitleStyle, SubtitleWord, TimelinePlan
from backend.server import app
from backend.smart_cutter import assemble_clips_under_8s, plan_target_slot_durations
from backend.sound_designer import build_audio_design_for_plan
from backend.source_cleaner import detect_source_crop
from backend.style_learner import delete_template, learn_from_video
from backend.thumbnail_builder import extract_best_thumbnail_frame, render_opening_thumbnail_assets


def _make_multi_scene_video(out_path: Path, scene_specs: list[tuple[str, float]], size: str = "360x640"):
    """Generate a synthetic video with distinct colored scenes using FFmpeg."""
    ffmpeg, _ = resolve_ffmpeg_binaries()
    inputs = []
    fparts = []
    for i, (color, dur) in enumerate(scene_specs):
        inputs.extend(["-f", "lavfi", "-i", f"color=c={color}:s={size}:r=30:d={dur}"])
        fparts.append(f"[{i}:v]")
    filter_complex = "".join(fparts) + f"concat=n={len(scene_specs)}:v=1:a=0[v]"
    cmd = [
        ffmpeg,
        "-y",
        *inputs,
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"FFmpeg failed: {res.stderr[-300:]}"


def _make_audio_mp3(out_path: Path, duration: float = 18.0):
    ffmpeg, _ = resolve_ffmpeg_binaries()
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"FFmpeg mp3 failed: {res.stderr[-300:]}"


def test_japanese_wrap_and_srt_roundtrip(tmp_path: Path):
    text = "東京の夜景はとても美しくて、何度も訪れたくなります。"
    wrapped = wrap_japanese_text(text, max_chars_per_line=14)
    assert "\n" in wrapped
    subs = [
        SubtitleEntry(index=1, start=0.2, end=2.8, text=wrapped),
        SubtitleEntry(index=2, start=3.0, end=5.5, text="次のシーンを見てみましょう！"),
    ]
    srt_file = export_srt(subs, tmp_path / "ja.srt")
    parsed = parse_srt(srt_file.read_text(encoding="utf-8"))
    assert len(parsed) == 2
    assert "東京の夜景" in parsed[0].text
    assert parsed[1].text == "次のシーンを見てみましょう！"

    # Test instant subtitle length rechunking (short 1-line vs long 2-line)
    short_subs = rechunk_subtitles(parsed, max_chars_per_line=8, max_lines=1, max_cue_duration=2.0)
    assert len(short_subs) >= 4
    assert all("\n" not in s.text for s in short_subs)
    assert all(len(s.text) <= 9 for s in short_subs)

    long_subs = rechunk_subtitles(short_subs, max_chars_per_line=22, max_lines=2, max_cue_duration=5.5)
    assert len(long_subs) < len(short_subs)


def test_under_8s_invariant_even_with_long_reference_shots(tmp_path: Path):
    # Reference video has a 12s shot + 3s shot + 10s shot -> cutter MUST split every clip < 8.0s
    ref_vid = tmp_path / "ref.mp4"
    _make_multi_scene_video(ref_vid, [("red", 3.0), ("blue", 11.0), ("green", 4.0)], size="360x640")
    tpl = learn_from_video(ref_vid, name="Test Long Shot Ref")
    try:
        assert tpl.aspect_ratio == "9:16"
        assert len(tpl.cut_durations) >= 2

        # Force a long 12s slot in template to prove hard <8s enforcement
        tpl.cut_durations = [12.0, 9.5, 3.2]
        slots = plan_target_slot_durations(total_duration=25.0, template=tpl, max_clip_seconds=7.5)
        assert len(slots) >= 4
        assert all(s < 8.0 for s in slots), f"Found slot >= 8s: {slots}"
        assert abs(sum(slots) - 25.0) < 0.05

        # Assemble real clips from a 30s source video (16:9 landscape -> 9:16 vertical cover)
        src_vid = tmp_path / "source_16x9.mp4"
        _make_multi_scene_video(
            src_vid,
            [("navy", 6.0), ("teal", 6.0), ("maroon", 6.0), ("olive", 6.0), ("purple", 6.0)],
            size="640x360",
        )
        clips, _warnings, _clean_notes, _crop_map, repeated_count = assemble_clips_under_8s(
            source_paths=[src_vid],
            total_duration=20.0,
            template=tpl,
            max_clip_seconds=7.5,
        )
        assert len(clips) >= 3
        assert repeated_count == 0, f"Should have 0 repeated clips when 30s source >= 20s target, got {repeated_count}"
        # Verify strictly non-overlapping source ranges (zero repetition!)
        ranges = sorted((c.source_start, c.source_start + c.source_duration) for c in clips)
        for i in range(len(ranges) - 1):
            assert ranges[i][1] <= ranges[i + 1][0] + 0.01, f"Overlapping source clips detected: {ranges}"
        for c in clips:
            assert c.source_duration < 8.0, f"Clip {c.order} source_duration >= 8s"
            assert c.target_duration < 8.0, f"Clip {c.order} target_duration >= 8s"
    finally:
        delete_template(tpl.id)


def test_full_pipeline_capcut_export_and_mp4_render(tmp_path: Path):
    # 1. Create Reference Video (9:16 vertical, 4 distinct scenes)
    ref_vid = tmp_path / "reference_sample.mp4"
    _make_multi_scene_video(
        ref_vid,
        [("crimson", 2.5), ("dodgerblue", 3.5), ("forestgreen", 2.8), ("gold", 3.2)],
        size="360x640",
    )
    tpl = learn_from_video(ref_vid, name="Ref Vertical Style")
    assert tpl.width == 360 and tpl.height == 640
    assert tpl.aspect_ratio == "9:16"
    assert len(tpl.cut_durations) >= 3

    # 2. Create 2 Source Videos + Japanese MP3 audio (14s)
    src1 = tmp_path / "src1.mp4"
    src2 = tmp_path / "src2.mp4"
    mp3 = tmp_path / "voice_ja.mp3"
    _make_multi_scene_video(src1, [("steelblue", 6.0), ("darkorange", 6.0)], size="640x360")
    _make_multi_scene_video(src2, [("seagreen", 6.0), ("indigo", 6.0)], size="640x360")
    _make_audio_mp3(mp3, duration=14.0)

    subs = [
        SubtitleEntry(
            index=1,
            start=0.5,
            end=4.2,
            text="今日は自動で動画を\n編集するテストです。",
            words=[
                SubtitleWord(start=0.5, end=1.2, text="今日は"),
                SubtitleWord(start=1.2, end=2.1, text="自動で"),
                SubtitleWord(start=2.1, end=4.2, text="動画を編集するテストです。"),
            ],
        ),
        SubtitleEntry(
            index=2,
            start=5.0,
            end=9.5,
            text="すべてのカットは\n8秒未満に制限されます。",
        ),
        SubtitleEntry(
            index=3,
            start=10.0,
            end=13.5,
            text="CapCut Proでも\nそのまま編集できます！",
        ),
    ]

    clips, _, clean_notes, crop_map, rep_count = assemble_clips_under_8s(
        source_paths=[src1, src2],
        total_duration=14.0,
        template=tpl,
        max_clip_seconds=6.5,
        subtitles=subs,
        remove_source_subtitles=True,
        min_bottom_sub_crop=0.16,
        timeline_start_offset=1.2,
    )
    assert len(clips) >= 3
    assert len(clean_notes) == 2
    assert rep_count == 0
    assert clips[0].target_start == pytest.approx(1.2, abs=0.05)
    assert all(c.source_duration < 8.0 and c.target_duration < 8.0 for c in clips)
    assert all(c.crop_bottom >= 0.16 for c in clips)

    # 2b. Build opening thumbnail from cleanest source frame + Japanese hook title
    thumb_dir = tmp_path / "thumb"
    best_frame = extract_best_thumbnail_frame([src1, src2], crop_map, thumb_dir / "best.jpg")
    thumb_cfg = render_opening_thumbnail_assets(
        OpeningThumbnailConfig(
            enabled=True,
            duration=1.2,
            source_image_path=str(best_frame),
            title_text="衝撃の自動編集テスト！",
            style_preset="hook_banner",
        ),
        width=tpl.width,
        height=tpl.height,
        out_dir=thumb_dir,
    )
    assert thumb_cfg.card_image_path and Path(thumb_cfg.card_image_path).exists()

    # 2c. Build subtle background white noise + engaging SFX
    audio_design = build_audio_design_for_plan(
        audio_duration=14.0,
        clips=clips,
        subtitles=subs,
        opening_thumbnail=thumb_cfg,
        out_dir=tmp_path / "audio_fx",
        enable_white_noise=True,
        noise_type="soft_white",
        noise_volume=0.08,
        enable_sfx=True,
        sfx_volume=0.45,
    )
    assert audio_design.noise_file_path and Path(audio_design.noise_file_path).exists()
    assert len(audio_design.sfx_events) >= 2
    assert any(e.sfx_type == "intro_boom" for e in audio_design.sfx_events)

    plan = TimelinePlan(
        job_id="test_e2e_job",
        project_name="E2E_JP_Project",
        template_id=tpl.id,
        template_name=tpl.name,
        width=tpl.width,
        height=tpl.height,
        fps=tpl.fps,
        audio_path=str(mp3),
        audio_name=mp3.name,
        audio_duration=14.0,
        max_clip_seconds=6.5,
        opening_thumbnail=thumb_cfg,
        audio_design=audio_design,
        clips=clips,
        subtitles=subs,
        subtitle_style=SubtitleStyle(font_size=9.5, color_hex="#FFFFFF", stroke_color_hex="#000000"),
        repeated_clips_count=rep_count,
    )

    # 3. Export to isolated CapCut Draft folder (CapCut 9.x schema check)
    fake_capcut_root = tmp_path / "capcut_root"
    fake_capcut_root.mkdir()
    (fake_capcut_root / "root_meta_info.json").write_text(
        json.dumps({"all_draft_store": [], "draft_ids": 0, "root_path": str(fake_capcut_root)}),
        encoding="utf-8",
    )
    draft_dir = export_to_capcut_draft(plan, target_root=fake_capcut_root, copy_media=True, register_in_capcut=True)
    assert (draft_dir / "draft_content.json").exists()
    assert (draft_dir / "draft_meta_info.json").exists()
    assert (draft_dir / "Timelines" / "project.json").exists()
    assert (draft_dir / "timeline_layout.json").exists()

    dc = json.loads((draft_dir / "draft_content.json").read_text(encoding="utf-8"))
    track_types = [t["type"] for t in dc["tracks"]]
    # video + 3 audio tracks (Voice MP3, White Noise Ambience, Sound Effects) + 2 text tracks (JP Sub + Thumbnail Title)
    assert track_types == ["video", "audio", "audio", "audio", "text", "text"]
    assert len(dc["tracks"][0]["segments"]) == len(clips) + 1  # +1 for opening thumbnail clip at 0.0s
    assert dc["tracks"][0]["segments"][0]["target_timerange"]["start"] == 0
    assert dc["tracks"][0]["segments"][0]["target_timerange"]["duration"] == 1_200_000
    assert dc["tracks"][2]["name"] == "White Noise Ambience"
    assert dc["tracks"][3]["name"] == "Sound Effects"
    assert len(dc["tracks"][3]["segments"]) >= 2
    assert len(dc["tracks"][4]["segments"]) == len(subs)
    assert (draft_dir / "Resources" / "media" / "opening_thumbnail.mp4").exists()
    # Check every CapCut video segment duration is strictly < 8,000,000 us
    for vseg in dc["tracks"][0]["segments"]:
        assert vseg["source_timerange"]["duration"] < 8_000_000
        assert vseg["target_timerange"]["duration"] < 8_000_000
    # Verify pre-cropped clean clips in Resources/media actually removed the bottom subtitle band (height < 360)
    clean_clips = list((draft_dir / "Resources" / "media").glob("clip_*_clean.mp4"))
    assert len(clean_clips) == len(clips)
    assert probe_media(clean_clips[0]).height < 360
    # Check Japanese text preserved inside CapCut subtitle JSON
    assert "今日は自動で動画を" in dc["materials"]["texts"][0]["content"]
    # Check root_meta_info registration
    rm = json.loads((fake_capcut_root / "root_meta_info.json").read_text(encoding="utf-8"))
    assert len(rm["all_draft_store"]) == 1
    assert rm["all_draft_store"][0]["draft_name"] == "E2E_JP_Project"

    # 4. Render directly to MP4 with FFmpeg + burned-in Japanese ASS subtitles
    out_mp4 = render_plan_to_mp4(plan, output_mp4=tmp_path / "final_jp.mp4", burn_subtitles=True)
    delete_template(tpl.id)
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    mp4_info = probe_media(out_mp4)
    assert mp4_info.has_video and mp4_info.has_audio
    assert mp4_info.width == 360 and mp4_info.height == 640
    assert 13.0 <= mp4_info.duration <= 15.0


def test_source_black_bar_and_hardsub_detection(tmp_path: Path):
    """Verify automatic detection of letterbox black bars + bottom hardcoded subtitle zone."""
    ffmpeg, _ = resolve_ffmpeg_binaries()
    vid = tmp_path / "letterboxed_sub.mp4"
    # 640x360 video with 40px top/bottom black bars + bright white high-contrast stripes simulating hardsub at bottom
    vf = (
        "drawbox=x=0:y=0:w=iw:h=36:color=black@1.0:t=fill,"
        "drawbox=x=0:y=ih-36:w=iw:h=36:color=black@1.0:t=fill,"
        "drawbox=x=120:y=ih-78:w=400:h=24:color=black@1.0:t=fill,"
        "drawbox=x=135:y=ih-72:w=370:h=12:color=white@1.0:t=fill"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=steelblue:s=640x360:r=24:d=4",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(vid),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0
    box = detect_source_crop(vid, remove_black_bars=True, remove_source_subtitles=True, min_bottom_sub_crop=0.10)
    assert box.detected_black_bars is True
    assert box.top >= 0.08
    assert box.bottom >= 0.18


def test_api_status_and_templates():
    client = TestClient(app)
    r = client.get("/api/status")
    assert r.status_code == 200
    st = r.json()
    assert st["ffmpeg_ok"] is True
    assert st["hard_max_clip_seconds"] < 8.0

    r2 = client.get("/api/templates")
    assert r2.status_code == 200
    assert isinstance(r2.json(), list)
    assert len(r2.json()) >= 1

    r3 = client.get("/api/update/status")
    assert r3.status_code == 200
    u = r3.json()
    assert u["current_version"] == st["app_version"]

    r4 = client.get("/api/audio/preview/noise/soft_white")
    assert r4.status_code == 200
    assert len(r4.content) > 10_000

    r5 = client.get("/api/audio/preview/sfx/whoosh")
    assert r5.status_code == 200
    assert len(r5.content) > 5_000


def test_updater_semver_comparison():
    from backend.updater import is_newer_version

    assert is_newer_version("v1.0.1", "1.0.0") is True
    assert is_newer_version("1.2.0", "1.1.9") is True
    assert is_newer_version("v1.0.0", "1.0.0") is False
    assert is_newer_version("0.9.9", "1.0.0") is False
