"""FFmpeg / FFprobe and OpenCV media inspection utilities."""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

from .config import resolve_ffmpeg_binaries


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int = 0
    height: int = 0
    fps: float = 30.0
    has_video: bool = False
    has_audio: bool = False
    file_size: int = 0


def format_aspect_ratio(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "16:9"
    ratio = width / height
    presets = [
        (9 / 16, "9:16"),
        (16 / 9, "16:9"),
        (1.0, "1:1"),
        (4 / 5, "4:5"),
        (3 / 4, "3:4"),
        (4 / 3, "4:3"),
        (21 / 9, "21:9"),
    ]
    best = min(presets, key=lambda p: abs(p[0] - ratio))
    if abs(best[0] - ratio) < 0.08:
        return best[1]
    g = math.gcd(width, height)
    return f"{width // g}:{height // g}"


def probe_media(path: str | Path) -> MediaInfo:
    """Inspect video or audio file using ffprobe (with OpenCV fallback)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file media: {p}")

    file_size = p.stat().st_size
    _, ffprobe = resolve_ffmpeg_binaries()

    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            fmt = data.get("format", {})
            streams = data.get("streams", [])
            duration = float(fmt.get("duration") or 0.0)
            width = 0
            height = 0
            fps = 30.0
            has_video = False
            has_audio = False

            for s in streams:
                ctype = s.get("codec_type")
                if ctype == "video" and not has_video:
                    # Skip attached cover art pictures in MP3 files
                    disp = s.get("disposition") or {}
                    if disp.get("attached_pic") == 1:
                        continue
                    has_video = True
                    width = int(s.get("width") or 0)
                    height = int(s.get("height") or 0)
                    # Handle rotation tags
                    tags = s.get("tags") or {}
                    rotate = int(tags.get("rotate") or 0)
                    for sd in s.get("side_data_list") or []:
                        if "rotation" in sd:
                            rotate = int(sd["rotation"])
                    if abs(rotate) in (90, 270):
                        width, height = height, width
                    r_fps = s.get("avg_frame_rate") or s.get("r_frame_rate") or "30/1"
                    if "/" in r_fps:
                        num, den = r_fps.split("/", 1)
                        if float(den) > 0:
                            val = float(num) / float(den)
                            if 1.0 <= val <= 120.0:
                                fps = round(val, 3)
                    if duration <= 0 and s.get("duration"):
                        duration = float(s["duration"])
                elif ctype == "audio":
                    has_audio = True
                    if duration <= 0 and s.get("duration"):
                        duration = float(s["duration"])

            return MediaInfo(
                path=str(p.resolve()),
                duration=round(duration, 3),
                width=width,
                height=height,
                fps=fps,
                has_video=has_video,
                has_audio=has_audio,
                file_size=file_size,
            )

    # Fallback via OpenCV for video
    cap = cv2.VideoCapture(str(p))
    if cap.isOpened():
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        cap.release()
        dur = (frame_count / fps) if fps > 0 else 0.0
        return MediaInfo(
            path=str(p.resolve()),
            duration=round(dur, 3),
            width=width,
            height=height,
            fps=round(fps, 3) if fps > 0 else 30.0,
            has_video=width > 0 and height > 0,
            has_audio=True,
            file_size=file_size,
        )
    raise RuntimeError(f"Không thể đọc thông tin media từ file: {p}")


def extract_thumbnail(video_path: str | Path, output_jpg: str | Path, timestamp: Optional[float] = None) -> bool:
    """Save a representative JPEG thumbnail from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    if timestamp is not None and fps > 0:
        target_frame = max(0, int(timestamp * fps))
    else:
        target_frame = int(total_frames * 0.25) if total_frames > 10 else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return False
    h, w = frame.shape[:2]
    max_side = 540
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    Path(output_jpg).parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(output_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]))


def extract_wav_16k(media_path: str | Path, output_wav: str | Path) -> Path:
    """Convert audio/mp3 to 16kHz mono WAV for fast Whisper ASR and audio energy analysis."""
    ffmpeg, _ = resolve_ffmpeg_binaries()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg lỗi khi chuyển đổi audio: {res.stderr[-400:]}")
    return out
