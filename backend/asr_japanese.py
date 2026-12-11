"""Japanese speech recognition (faster-whisper) & SRT/word-timing utilities."""
from __future__ import annotations

import re
import tempfile
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .media_utils import extract_wav_16k
from .models import SubtitleEntry, SubtitleWord


def _load_wav_16k_float32(wav_path: Path) -> np.ndarray:
    """Read a 16kHz mono 16-bit PCM WAV directly into float32 numpy array (bypasses PyAV)."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio

_MODEL_CACHE: dict[str, object] = {}
_JP_BREAK_CHARS = set("。！？!?、,…・\n ")


def _load_whisper_model(model_size: str = "small"):
    """Load and cache faster-whisper model with automatic CUDA -> CPU fallback."""
    if model_size in _MODEL_CACHE:
        return _MODEL_CACHE[model_size]

    from faster_whisper import WhisperModel  # type: ignore

    # Try CUDA first if available, gracefully fall back to CPU int8 if CUDA libs are absent
    device_attempts = []
    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            device_attempts.append(("cuda", "float16"))
    except Exception:
        pass
    device_attempts.append(("cpu", "int8"))

    last_err = None
    for device, compute_type in device_attempts:
        try:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            _MODEL_CACHE[model_size] = model
            return model
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Không thể khởi tạo mô hình Whisper '{model_size}': {last_err}")


def wrap_japanese_text(text: str, max_chars_per_line: int = 16, max_lines: int = 2) -> str:
    """Wrap a Japanese subtitle cleanly onto 1 or 2 lines."""
    clean = re.sub(r"\s+", "", text.strip())
    if max_lines <= 1 or len(clean) <= max_chars_per_line:
        return clean

    # Prefer breaking near the middle on punctuation if possible
    mid = len(clean) // 2
    best_split = None
    best_dist = 999
    for idx, ch in enumerate(clean):
        if ch in _JP_BREAK_CHARS and 3 <= idx < len(clean) - 2:
            split_pos = idx + 1
            if split_pos <= max_chars_per_line and (len(clean) - split_pos) <= max_chars_per_line + 3:
                dist = abs(split_pos - mid)
                if dist < best_dist:
                    best_dist = dist
                    best_split = split_pos

    if best_split is None:
        best_split = min(max_chars_per_line, max(4, mid))

    line1 = clean[:best_split].strip()
    line2 = clean[best_split:].strip()
    if not line2:
        return line1
    return f"{line1}\n{line2}"


def _split_words_into_entries(
    words: list[SubtitleWord],
    max_chars_per_cue: int = 28,
    max_chars_per_line: int = 16,
    max_lines: int = 2,
    max_cue_duration: float = 4.0,
) -> list[SubtitleEntry]:
    """Chunk Whisper word tokens into punchy, well-timed Japanese subtitle cues."""
    if not words:
        return []

    cues: list[list[SubtitleWord]] = []
    buf: list[SubtitleWord] = []
    buf_chars = 0

    for w in words:
        tok = w.text.strip()
        if not tok:
            continue
        if not buf:
            buf = [w]
            buf_chars = len(tok)
            continue

        gap = w.start - buf[-1].end
        projected_dur = w.end - buf[0].start
        ends_sentence = buf[-1].text.strip()[-1:] in ("。", "！", "？", "!", "?")
        ends_clause = buf[-1].text.strip()[-1:] in ("、", ",", "…")

        min_chars_before_dur_split = max(3, min(6, max_chars_per_cue // 2))
        should_flush = (
            ends_sentence
            or gap >= 0.45
            or (buf_chars + len(tok) > max_chars_per_cue)
            or (projected_dur > max_cue_duration and buf_chars >= min_chars_before_dur_split)
            or (ends_clause and buf_chars >= max(4, int(max_chars_per_line * 0.85)))
        )
        if should_flush:
            cues.append(buf)
            buf = [w]
            buf_chars = len(tok)
        else:
            buf.append(w)
            buf_chars += len(tok)

    if buf:
        cues.append(buf)

    entries: list[SubtitleEntry] = []
    for idx, group in enumerate(cues, start=1):
        raw_text = "".join(w.text.strip() for w in group).strip()
        if not raw_text:
            continue
        start_t = max(0.0, round(group[0].start, 3))
        end_t = max(start_t + 0.2, round(group[-1].end, 3))
        wrapped = wrap_japanese_text(raw_text, max_chars_per_line=max_chars_per_line, max_lines=max_lines)
        entries.append(
            SubtitleEntry(
                index=idx,
                start=start_t,
                end=end_t,
                text=wrapped,
                words=group,
            )
        )

    for i in range(len(entries) - 1):
        if entries[i].end > entries[i + 1].start:
            entries[i].end = max(entries[i].start + 0.12, round(entries[i + 1].start - 0.02, 3))
    return entries


def rechunk_subtitles(
    entries: list[SubtitleEntry],
    max_chars_per_line: int = 16,
    max_lines: int = 2,
    max_cue_duration: float = 4.0,
) -> list[SubtitleEntry]:
    """
    Instantly re-split or re-merge existing Japanese subtitles to a new desired length
    (character count, line count, and max cue duration) without re-running Whisper!
    """
    if not entries:
        return []

    safe_chars = max(5, min(42, int(max_chars_per_line)))
    safe_lines = 1 if int(max_lines) <= 1 else 2
    safe_dur = max(1.0, min(8.0, float(max_cue_duration)))
    max_cue_chars = safe_chars * safe_lines

    all_words: list[SubtitleWord] = []
    for sub in sorted(entries, key=lambda e: e.start):
        if sub.words:
            all_words.extend(sub.words)
        else:
            raw = re.sub(r"\s+", "", sub.text.strip())
            if not raw:
                continue
            dur = max(0.2, sub.end - sub.start)
            n = len(raw)
            # Interpolate per-character timings cleanly so arbitrary lengths work even for imported SRTs
            for i, ch in enumerate(raw):
                ws = sub.start + (dur * i / n)
                we = sub.start + (dur * (i + 1) / n)
                all_words.append(SubtitleWord(start=round(ws, 3), end=round(we, 3), text=ch))

    return _split_words_into_entries(
        all_words,
        max_chars_per_cue=max_cue_chars,
        max_chars_per_line=safe_chars,
        max_lines=safe_lines,
        max_cue_duration=safe_dur,
    )


def transcribe_japanese_audio(
    audio_path: str | Path,
    model_size: str = "small",
    max_chars_per_line: int = 16,
    max_lines: int = 2,
    max_cue_duration: float = 4.0,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[SubtitleEntry]:
    """Transcribe a Japanese MP3/WAV file into timestamped Japanese SubtitleEntry items."""
    audio_p = Path(audio_path)
    if not audio_p.exists():
        raise FileNotFoundError(f"Không tìm thấy file âm thanh: {audio_p}")

    if progress_cb:
        progress_cb("Đang chuẩn bị âm thanh 16kHz cho AI nhận diện tiếng Nhật...")

    with tempfile.TemporaryDirectory(prefix="autoedit_asr_") as tmpdir:
        wav_path = extract_wav_16k(audio_p, Path(tmpdir) / "audio_16k.wav")
        audio_array = _load_wav_16k_float32(wav_path)

        if progress_cb:
            progress_cb(f"Đang tải mô hình Whisper ({model_size}) và nhận diện giọng nói tiếng Nhật...")

        model = _load_whisper_model(model_size)
        try:
            segments, _info = model.transcribe(
                audio_array,
                language="ja",
                beam_size=5,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350},
                word_timestamps=True,
                condition_on_previous_text=True,
            )
            seg_list = list(segments)
        except Exception as exc:
            # If CUDA runtime fails mid-transcribe (e.g. missing cublas/cudnn DLL), retry on CPU
            if "cublas" in str(exc).lower() or "cudnn" in str(exc).lower() or "cuda" in str(exc).lower():
                from faster_whisper import WhisperModel  # type: ignore

                if progress_cb:
                    progress_cb("Chuyển sang CPU int8 để nhận diện ổn định hơn...")
                cpu_model = WhisperModel(model_size, device="cpu", compute_type="int8")
                _MODEL_CACHE[model_size] = cpu_model
                segments, _info = cpu_model.transcribe(
                    audio_array,
                    language="ja",
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350},
                    word_timestamps=True,
                )
                seg_list = list(segments)
            else:
                raise

    all_words: list[SubtitleWord] = []
    fallback_entries: list[SubtitleEntry] = []

    for seg in seg_list:
        seg_words = getattr(seg, "words", None) or []
        if seg_words:
            for w in seg_words:
                txt = (w.word or "").strip()
                if txt:
                    all_words.append(
                        SubtitleWord(
                            start=round(float(w.start), 3),
                            end=round(float(w.end), 3),
                            text=txt,
                        )
                    )
        else:
            txt = (seg.text or "").strip()
            if txt:
                fallback_entries.append(
                    SubtitleEntry(
                        index=len(fallback_entries) + 1,
                        start=round(float(seg.start), 3),
                        end=max(round(float(seg.start), 3) + 0.3, round(float(seg.end), 3)),
                        text=wrap_japanese_text(txt, max_chars_per_line=max_chars_per_line),
                    )
                )

    if all_words:
        safe_lines = 1 if int(max_lines) <= 1 else 2
        max_cue_chars = max(5, max_chars_per_line * safe_lines)
        entries = _split_words_into_entries(
            all_words,
            max_chars_per_cue=max_cue_chars,
            max_chars_per_line=max_chars_per_line,
            max_lines=safe_lines,
            max_cue_duration=max_cue_duration,
        )
    else:
        entries = rechunk_subtitles(
            fallback_entries,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
            max_cue_duration=max_cue_duration,
        )

    # Prevent minor overlaps between consecutive cues
    for i in range(len(entries) - 1):
        if entries[i].end > entries[i + 1].start:
            entries[i].end = max(entries[i].start + 0.15, round(entries[i + 1].start - 0.02, 3))

    return entries


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def export_srt(subtitles: list[SubtitleEntry], output_path: str | Path) -> Path:
    """Write subtitles to a UTF-8 SRT file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, sub in enumerate(subtitles, start=1):
        lines.append(str(idx))
        lines.append(f"{_fmt_srt_time(sub.start)} --> {_fmt_srt_time(sub.end)}")
        lines.append(sub.text.strip())
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def parse_srt(srt_text: str) -> list[SubtitleEntry]:
    """Parse SRT content into SubtitleEntry objects."""
    time_re = re.compile(
        r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
    )
    blocks = re.split(r"\r?\n\r?\n+", srt_text.strip())
    entries: list[SubtitleEntry] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        text_start_idx = 0
        for i, ln in enumerate(lines):
            m = time_re.search(ln)
            if m:
                text_start_idx = i + 1
                break
        if not m:
            continue
        sh, sm, ss, sms, eh, em, es, ems = map(int, m.groups())
        start_s = round(sh * 3600 + sm * 60 + ss + sms / 1000.0, 3)
        end_s = round(eh * 3600 + em * 60 + es + ems / 1000.0, 3)
        txt = "\n".join(lines[text_start_idx:]).strip()
        if txt and end_s > start_s:
            entries.append(
                SubtitleEntry(
                    index=len(entries) + 1,
                    start=start_s,
                    end=end_s,
                    text=txt,
                )
            )
    return entries
