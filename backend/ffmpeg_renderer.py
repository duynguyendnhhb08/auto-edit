"""Direct MP4 Renderer using FFmpeg + styled Japanese ASS subtitles."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from .config import OUTPUTS_DIR, detect_windows_jp_font_name, resolve_ffmpeg_binaries
from .models import SubtitleEntry, SubtitleStyle, TimelinePlan
from .sound_designer import render_combined_sfx_and_noise_bed


def _hex_to_ass_color(hex_color: str, alpha: float = 1.0) -> str:
    """Convert #RRGGBB + opacity (0..1) into ASS &HAABBGGRR format (00=opaque, FF=transparent)."""
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) != 6:
        h = "FFFFFF"
    r, g, b = h[0:2], h[2:4], h[4:6]
    ass_alpha = max(0, min(255, int(round((1.0 - max(0.0, min(1.0, alpha))) * 255))))
    return f"&H{ass_alpha:02X}{b.upper()}{g.upper()}{r.upper()}"


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360_000
    m = (cs_total % 360_000) // 6_000
    s = (cs_total % 6_000) // 100
    cs = cs_total % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    subtitles: list[SubtitleEntry],
    style: SubtitleStyle,
    width: int,
    height: int,
    output_ass: Path,
) -> Path:
    """Generate a styled Advanced SubStation Alpha (.ass) file for crisp Japanese burn-in."""
    font_name = style.font_family or detect_windows_jp_font_name()
    # Map CapCut font size (~5..14) to ASS pixel size proportional to video height
    # On 1920px height, CapCut size 10.0 is roughly 72px; on 1080px height, size 7.5 is ~54px
    font_px = max(24, int(round(style.font_size * (height / 260.0))))
    primary = _hex_to_ass_color(style.color_hex, 1.0)
    outline_col = _hex_to_ass_color(style.stroke_color_hex, 1.0)
    back_col = _hex_to_ass_color(style.bg_color_hex, style.bg_alpha if style.bg_enabled else 0.55)

    # BorderStyle 3 = opaque box, 1 = outline + drop shadow
    border_style = 3 if style.bg_enabled else 1
    outline_px = max(1.0, round(style.stroke_width * (height / 1280.0), 1)) if style.stroke_width > 0 else 0.0
    shadow_px = 0.0 if style.bg_enabled else max(1.5, round(height / 640.0, 1))
    bold_flag = -1 if style.bold else 0

    # Alignment: bottom=2, middle=5, top=8 (adjusted for left/right)
    y_pos_px = int(round(height * float(style.position_y_ratio)))
    x_pos_px = width // 2
    if style.alignment == "left":
        an = 4
        x_pos_px = int(round(width * 0.08))
    elif style.alignment == "right":
        an = 6
        x_pos_px = int(round(width * 0.92))
    else:
        an = 5  # Centered on explicit (\pos(x,y))

    margin_lr = max(24, int(round(width * 0.06)))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_px},{primary},{primary},{outline_col},{back_col},{bold_flag},0,0,0,100,100,0,0,{border_style},{outline_px},{shadow_px},{an},{margin_lr},{margin_lr},40,128

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for sub in subtitles:
        txt = sub.text.strip()
        if not txt or sub.end <= sub.start:
            continue
        safe_txt = txt.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")
        events.append(
            f"Dialogue: 0,{_fmt_ass_time(sub.start)},{_fmt_ass_time(sub.end)},Default,,0,0,0,,{{\\an{an}\\pos({x_pos_px},{y_pos_px})}}{safe_txt}"
        )

    output_ass.parent.mkdir(parents=True, exist_ok=True)
    output_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
    return output_ass


def _escape_ffmpeg_filter_path(p: Path) -> str:
    """Escape a Windows path for FFmpeg filtergraph (e.g. C\\:/dir/file.ass)."""
    s = p.resolve().as_posix()
    s = s.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return s


def render_plan_to_mp4(
    plan: TimelinePlan,
    output_mp4: Optional[Path] = None,
    burn_subtitles: bool = True,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Path:
    """Render a TimelinePlan directly into a finished H.264/AAC MP4 video via FFmpeg."""
    if not plan.clips:
        raise ValueError("Timeline chưa có đoạn video nào để render.")

    for c in plan.clips:
        if c.source_duration >= 8.0 or c.target_duration >= 8.0:
            raise ValueError(f"Clip #{c.order} vượt giới hạn < 8 giây ({c.source_duration}s).")

    ffmpeg, _ = resolve_ffmpeg_binaries()
    if output_mp4 is None:
        safe_name = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in plan.project_name).strip()
        output_mp4 = OUTPUTS_DIR / f"{safe_name or plan.job_id}_{plan.job_id}.mp4"
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    w = int(plan.width) - (int(plan.width) % 2)
    h = int(plan.height) - (int(plan.height) % 2)
    fps = float(plan.fps or 30.0)

    with tempfile.TemporaryDirectory(prefix="autoedit_render_") as tmpdir:
        tmp = Path(tmpdir)
        part_files: list[Path] = []
        total_clips = len(plan.clips)

        # Step 0: Opening Thumbnail intro segment (0.0s -> thumb.duration) if enabled
        thumb = plan.opening_thumbnail
        if thumb and thumb.enabled and thumb.duration >= 0.3:
            thumb_img = thumb.card_image_path or thumb.bg_image_path
            if thumb_img and Path(thumb_img).exists():
                if progress_cb:
                    progress_cb(f"Đang dựng thumbnail mở đầu ({thumb.duration:.1f}s)...", 8)
                thumb_part = tmp / "part_0000_thumb.mp4"
                t_cmd = [
                    ffmpeg,
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    str(thumb_img),
                    "-t",
                    f"{thumb.duration:.3f}",
                    "-an",
                    "-vf",
                    f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps:.3f},setsar=1,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    "-r",
                    f"{fps:.3f}",
                    str(thumb_part),
                ]
                tres = subprocess.run(t_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if tres.returncode != 0:
                    raise RuntimeError(f"FFmpeg lỗi khi dựng thumbnail mở đầu: {tres.stderr[-300:]}")
                part_files.append(thumb_part)

        # Step 1: Cut & normalize each <8s clip individually (fast, low RAM, zero cmd-length issues)
        for i, clip in enumerate(plan.clips, start=1):
            if progress_cb:
                pct = int(10 + (i / max(1, total_clips)) * 55)
                progress_cb(f"Đang cắt & chuẩn hóa clip {i}/{total_clips} ({clip.source_duration:.1f}s < 8s)...", pct)

            part_path = tmp / f"part_{i:04d}.mp4"
            vf_parts: list[str] = []
            # First strip black bars & original hardcoded subtitles from the source clip
            if (clip.crop_top + clip.crop_bottom + clip.crop_left + clip.crop_right) > 0.005:
                cw_f = max(0.2, 1.0 - clip.crop_left - clip.crop_right)
                ch_f = max(0.2, 1.0 - clip.crop_top - clip.crop_bottom)
                vf_parts.append(
                    f"crop=max(2\\,trunc(iw*{cw_f:.4f}/2)*2):max(2\\,trunc(ih*{ch_f:.4f}/2)*2):"
                    f"trunc(iw*{clip.crop_left:.4f}/2)*2:trunc(ih*{clip.crop_top:.4f}/2)*2"
                )
            vf_parts.extend(
                [
                    f"scale={w}:{h}:force_original_aspect_ratio=increase",
                    f"crop={w}:{h}",
                    f"fps={fps:.3f}",
                    "setsar=1",
                    "format=yuv420p",
                ]
            )
            if abs(clip.speed - 1.0) > 0.01:
                vf_parts.insert(0, f"setpts=PTS/{clip.speed:.4f}")
            if plan.transition_style == "dip_black" and clip.target_duration >= 1.2:
                fade_d = min(0.25, plan.transition_duration or 0.25)
                fade_out_st = max(0.0, clip.target_duration - fade_d)
                vf_parts.append(f"fade=t=in:st=0:d={fade_d:.2f}")
                vf_parts.append(f"fade=t=out:st={fade_out_st:.2f}:d={fade_d:.2f}")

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
                ",".join(vf_parts),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-r",
                f"{fps:.3f}",
                str(part_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg lỗi khi cắt clip #{i}: {res.stderr[-400:]}")
            part_files.append(part_path)

        # Step 2: Concatenate normalized video segments
        if progress_cb:
            progress_cb("Đang ghép các đoạn video & đồng bộ file MP3...", 72)

        concat_list = tmp / "concat.txt"
        concat_lines = [f"file '{pf.resolve().as_posix()}'" for pf in part_files]
        concat_list.write_text("\n".join(concat_lines), encoding="utf-8")

        merged_video = tmp / "merged_video.mp4"
        concat_cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(merged_video),
        ]
        res = subprocess.run(concat_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg lỗi khi ghép timeline: {res.stderr[-400:]}")

        # Step 3: Mux Japanese MP3 + Background White Noise + SFX + burn Japanese ASS subtitles
        if progress_cb:
            progress_cb("Đang mix âm thanh (MP3 + tiếng ồn trắng + SFX), gắn sub Nhật & xuất MP4...", 85)

        total_dur_s = max(
            plan.audio_duration,
            max((c.target_start + c.target_duration for c in plan.clips), default=0.0),
        )
        fx_bed_wav: Optional[Path] = None
        if plan.audio_design is not None:
            fx_bed_wav = render_combined_sfx_and_noise_bed(
                audio_design=plan.audio_design,
                total_duration=total_dur_s,
                output_wav=tmp / "sound_design_bed.wav",
            )

        final_cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(merged_video),
            "-i",
            str(plan.audio_path),
        ]
        if fx_bed_wav and fx_bed_wav.exists():
            final_cmd.extend(["-i", str(fx_bed_wav)])

        filter_chains: list[str] = []
        v_map = "0:v:0"
        if burn_subtitles and plan.subtitles:
            ass_path = tmp / "subtitles_ja.ass"
            build_ass_subtitles(plan.subtitles, plan.subtitle_style, w, h, ass_path)
            escaped_ass = _escape_ffmpeg_filter_path(ass_path)
            filter_chains.append(f"[0:v]ass='{escaped_ass}'[vout]")
            v_map = "[vout]"

        a_map = "1:a:0"
        if fx_bed_wav and fx_bed_wav.exists():
            filter_chains.append(
                "[1:a]aresample=44100[voice];[2:a]aresample=44100[fx];"
                "[voice][fx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[aout]"
            )
            a_map = "[aout]"

        if filter_chains:
            final_cmd.extend(["-filter_complex", ";".join(filter_chains)])

        final_cmd.extend(["-map", v_map, "-map", a_map])
        if v_map == "[vout]":
            final_cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "19"])
        else:
            final_cmd.extend(["-c:v", "copy"])

        final_cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_mp4),
            ]
        )

        res = subprocess.run(final_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg lỗi khi render MP4 cuối: {res.stderr[-500:]}")

    if progress_cb:
        progress_cb("Render MP4 hoàn tất!", 100)
    return output_mp4.resolve()
