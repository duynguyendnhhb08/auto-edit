"""Studio Sound Designer: subtle background white-noise beds & engaging procedural SFX."""
from __future__ import annotations

import math
import uuid
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from .models import AudioDesignConfig, OpeningThumbnailConfig, SoundEffectEvent, SubtitleEntry, TimelineClip

SAMPLE_RATE = 44100

SFX_LABELS = {
    "intro_boom": "Intro Boom (Mở đầu)",
    "whoosh": "Whoosh (Vút chuyển cảnh)",
    "whoosh_soft": "Soft Whoosh (Chuyển cảnh nhẹ)",
    "pop": "Pop (Nhấn nhá)",
    "chime": "Chime Sparkle (Điểm nhấn)",
    "riser": "Riser (Dẫn cao trào)",
}

_JP_EMPHASIS_MARKERS = ("！", "!", "？", "?", "驚", "衝撃", "秘密", "実は", "絶対", "ヤバ", "すご", "注意")


def _write_stereo_wav(path: Path, stereo: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """Write float32 stereo array (-1..1, shape (N, 2)) as 16-bit PCM stereo WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = np.nan_to_num(stereo, nan=0.0, posinf=0.98, neginf=-0.98)
    clipped = np.clip(clean, -0.98, 0.98)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path.resolve()


def _read_stereo_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch == 1:
        return np.stack([data, data], axis=1)
    return data.reshape(-1, nch)[:, :2]


def _fft_bandpass(signal: np.ndarray, low_hz: float, high_hz: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Clean zero-phase FFT bandpass filter using pure NumPy."""
    n = len(signal)
    if n < 8:
        return signal
    spec = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    # Smooth cosine roll-off at cutoff edges to avoid ringing
    mask = np.ones_like(freqs)
    if low_hz > 0:
        mask *= np.clip((freqs - low_hz * 0.5) / max(1.0, low_hz * 0.7), 0.0, 1.0)
    if high_hz < sr * 0.5:
        mask *= np.clip((high_hz * 1.35 - freqs) / max(1.0, high_hz * 0.55), 0.0, 1.0)
    return np.fft.irfft(spec * mask, n=n).astype(np.float32)


def _pink_noise_1d(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate smooth 1/f pink noise via spectral shaping."""
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    scale = np.ones_like(freqs)
    nz = freqs > 20.0
    scale[nz] = 1.0 / np.sqrt(freqs[nz] / 20.0)
    scale[~nz] = 0.0
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(pink * pink))) + 1e-8
    return pink / (rms * 3.2)


def synthesize_noise_bed(
    duration: float,
    noise_type: str = "soft_white",
    output_path: Optional[Path] = None,
    seed: int = 42,
) -> tuple[np.ndarray, Optional[Path]]:
    """
    Generate a pleasant, non-fatiguing ambient background noise bed:
    - soft_white: gentle filtered white+pink room air (180Hz - 5800Hz)
    - pink_warm: warm cozy 1/f pink noise (100Hz - 3800Hz)
    - soft_rain: smooth organic rain-like modulated ambience
    - vinyl_crackle: warm room tone with subtle nostalgic vinyl pops
    """
    n = max(SAMPLE_RATE // 2, int(round(duration * SAMPLE_RATE)))
    rng = np.random.default_rng(seed)

    if noise_type == "pink_warm":
        l = _fft_bandpass(_pink_noise_1d(n, rng), 90.0, 3600.0)
        r = _fft_bandpass(_pink_noise_1d(n, rng), 90.0, 3600.0)
    elif noise_type == "soft_rain":
        l = _fft_bandpass(_pink_noise_1d(n, rng), 220.0, 6200.0)
        r = _fft_bandpass(_pink_noise_1d(n, rng), 220.0, 6200.0)
        t = np.linspace(0.0, duration, n, dtype=np.float32)
        swell_l = 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.18 * t + 0.3)
        swell_r = 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.21 * t + 1.9)
        l = l * swell_l
        r = r * swell_r
    elif noise_type == "vinyl_crackle":
        l = _fft_bandpass(_pink_noise_1d(n, rng), 110.0, 3400.0) * 0.8
        r = _fft_bandpass(_pink_noise_1d(n, rng), 110.0, 3400.0) * 0.8
        # Sparse gentle crackle ticks (~5 ticks/sec)
        num_ticks = max(2, int(duration * 5))
        positions = rng.integers(SAMPLE_RATE // 10, max(SAMPLE_RATE // 10 + 1, n - 400), size=num_ticks)
        for pos in positions:
            amp = float(rng.uniform(0.08, 0.24))
            decay = np.exp(-np.linspace(0, 7, 120, dtype=np.float32))
            tick = rng.standard_normal(120).astype(np.float32) * decay * amp
            pan = float(rng.uniform(0.3, 0.7))
            l[pos : pos + 120] += tick * pan
            r[pos : pos + 120] += tick * (1.0 - pan)
    else:
        # soft_white (default): crisp yet warm gentle white/pink blend so it feels airy, never harsh
        w_l = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 200.0, 5600.0) * 0.12
        w_r = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 200.0, 5600.0) * 0.12
        p_l = _fft_bandpass(_pink_noise_1d(n, rng), 120.0, 4800.0) * 0.55
        p_r = _fft_bandpass(_pink_noise_1d(n, rng), 120.0, 4800.0) * 0.55
        l = w_l + p_l
        r = w_r + p_r

    stereo = np.stack([l, r], axis=1)
    # Normalize bed to consistent target RMS (~0.18) before user volume scaling
    rms = float(np.sqrt(np.mean(stereo * stereo))) + 1e-8
    stereo = stereo * (0.18 / rms)

    # Gentle fade-in (0.4s) & fade-out (0.6s)
    fi = min(n // 4, int(0.4 * SAMPLE_RATE))
    fo = min(n // 4, int(0.6 * SAMPLE_RATE))
    if fi > 1:
        stereo[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    if fo > 1:
        stereo[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    saved = _write_stereo_wav(output_path, stereo) if output_path else None
    return stereo, saved


def synthesize_sfx(sfx_type: str, output_path: Optional[Path] = None) -> tuple[np.ndarray, float, Optional[Path]]:
    """
    Synthesize crisp, studio-style procedural sound effects (44.1kHz stereo).
    Returns: (stereo_array, duration_seconds, saved_path)
    """
    rng = np.random.default_rng(abs(hash(sfx_type)) % (2**31))

    if sfx_type == "intro_boom":
        # Punchy cinematic sub-drop + bright air transient (0.75s)
        dur = 0.75
        n = int(dur * SAMPLE_RATE)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        freq = 125.0 * np.exp(-t * 5.2) + 36.0
        phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
        sub = np.sin(phase) * np.exp(-t * 4.4)
        # Warm 2nd harmonic punch
        punch = np.sin(phase * 2.0) * np.exp(-t * 14.0) * 0.35
        # Short crisp noise transient at attack
        air = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 600.0, 4500.0) * np.exp(-t * 18.0) * 0.28
        # Tiny attack ramp (4ms) to avoid digital click
        atk = np.minimum(1.0, t / 0.004)
        mono = (sub + punch + air) * atk
        stereo = np.stack([mono, mono], axis=1)

    elif sfx_type in ("whoosh", "whoosh_soft"):
        # Smooth stereo bandpass-swept whoosh (0.34s / 0.42s)
        dur = 0.34 if sfx_type == "whoosh" else 0.42
        n = int(dur * SAMPLE_RATE)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.maximum(0.0, np.sin(math.pi * (t / dur))) ** 1.7
        # Blend low + mid + high filtered noise bands with staggered temporal peaks for authentic sweep
        raw_l = rng.standard_normal(n).astype(np.float32)
        raw_r = rng.standard_normal(n).astype(np.float32)
        low_l = _fft_bandpass(raw_l, 160.0, 650.0) * (np.exp(-((t - dur * 0.32) / (dur * 0.24)) ** 2))
        mid_l = _fft_bandpass(raw_l, 550.0, 2200.0) * (np.exp(-((t - dur * 0.50) / (dur * 0.22)) ** 2))
        hi_l = _fft_bandpass(raw_l, 1800.0, 5400.0) * (np.exp(-((t - dur * 0.62) / (dur * 0.18)) ** 2))
        low_r = _fft_bandpass(raw_r, 160.0, 650.0) * (np.exp(-((t - dur * 0.36) / (dur * 0.24)) ** 2))
        mid_r = _fft_bandpass(raw_r, 550.0, 2200.0) * (np.exp(-((t - dur * 0.54) / (dur * 0.22)) ** 2))
        hi_r = _fft_bandpass(raw_r, 1800.0, 5400.0) * (np.exp(-((t - dur * 0.66) / (dur * 0.18)) ** 2))

        gain = 0.85 if sfx_type == "whoosh" else 0.58
        # Gentle left-to-right stereo motion
        pan_l = np.linspace(1.0, 0.55, n, dtype=np.float32)
        pan_r = np.linspace(0.55, 1.0, n, dtype=np.float32)
        l = (low_l * 0.7 + mid_l * 1.0 + hi_l * 0.65) * env * pan_l * gain
        r = (low_r * 0.7 + mid_r * 1.0 + hi_r * 0.65) * env * pan_r * gain
        stereo = np.stack([l, r], axis=1)

    elif sfx_type == "pop":
        # Snappy TikTok/YouTube caption bubble pop (0.11s)
        dur = 0.11
        n = int(dur * SAMPLE_RATE)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        freq = 300.0 + 780.0 * (1.0 - np.exp(-t * 48.0))
        phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
        env = np.minimum(1.0, t / 0.004) * np.exp(-t * 36.0)
        mono = (np.sin(phase) + 0.25 * np.sin(phase * 2.0)) * env * 0.75
        stereo = np.stack([mono, mono], axis=1)

    elif sfx_type == "chime":
        # Bright sparkling Japanese emphasis bell (0.62s)
        dur = 0.62
        n = int(dur * SAMPLE_RATE)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.006)
        # C6 (1046.5Hz), G6 (1568Hz), E7 (2637Hz) with gentle shimmer
        sig1 = np.sin(2.0 * math.pi * 1046.5 * t) * np.exp(-t * 5.8) * 0.50
        sig2 = np.sin(2.0 * math.pi * 1568.0 * t) * np.exp(-t * 7.2) * 0.35
        sig3 = np.sin(2.0 * math.pi * 2637.0 * t) * np.exp(-t * 10.5) * 0.18
        # Slight stereo spread
        l = (sig1 + sig2 * 1.08 + sig3 * 0.9) * atk
        r = (sig1 + sig2 * 0.92 + sig3 * 1.1) * atk
        stereo = np.stack([l, r], axis=1)

    else:
        # riser: smooth rising sweep leading into a cut (0.55s)
        dur = 0.55
        n = int(dur * SAMPLE_RATE)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        prog = t / dur
        raw = rng.standard_normal(n).astype(np.float32)
        lo = _fft_bandpass(raw, 250.0, 1200.0) * (1.0 - prog * 0.5)
        hi = _fft_bandpass(raw, 1200.0, 5200.0) * (prog ** 1.8)
        tone_f = 220.0 + 660.0 * (prog ** 2.0)
        tone = np.sin(2.0 * math.pi * np.cumsum(tone_f) / SAMPLE_RATE) * 0.18 * (prog ** 1.5)
        env = (prog ** 1.6) * np.minimum(1.0, (dur - t) / 0.025)
        mono = (lo * 0.35 + hi * 0.7 + tone) * env * 0.75
        stereo = np.stack([mono, mono], axis=1)

    # Normalize peak cleanly to ~0.78
    peak = float(np.max(np.abs(stereo))) + 1e-8
    stereo = (stereo / peak) * 0.78
    saved = _write_stereo_wav(output_path, stereo) if output_path else None
    return stereo, round(dur, 3), saved


def build_audio_design_for_plan(
    audio_duration: float,
    clips: list[TimelineClip],
    subtitles: list[SubtitleEntry],
    opening_thumbnail: Optional[OpeningThumbnailConfig],
    out_dir: Path,
    enable_white_noise: bool = True,
    noise_type: str = "soft_white",
    noise_volume: float = 0.08,
    enable_sfx: bool = True,
    sfx_volume: float = 0.45,
    sfx_on_intro: bool = True,
    sfx_on_cuts: bool = True,
    sfx_on_sub_emphasis: bool = True,
    sfx_min_gap_seconds: float = 2.8,
) -> AudioDesignConfig:
    """
    Generate the background white-noise bed WAV and smartly place engaging SFX
    aligned to the opening thumbnail, scene cuts, and highlighted Japanese captions.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_noise_type = noise_type if noise_type in ("soft_white", "pink_warm", "soft_rain", "vinyl_crackle") else "soft_white"
    cfg = AudioDesignConfig(
        enable_white_noise=enable_white_noise,
        noise_type=safe_noise_type,  # type: ignore[arg-type]
        noise_volume=round(max(0.0, min(0.40, float(noise_volume))), 3),
        enable_sfx=enable_sfx,
        sfx_volume=round(max(0.0, min(1.2, float(sfx_volume))), 3),
        sfx_on_intro=sfx_on_intro,
        sfx_on_cuts=sfx_on_cuts,
        sfx_on_sub_emphasis=sfx_on_sub_emphasis,
        sfx_min_gap_seconds=max(1.0, float(sfx_min_gap_seconds)),
    )

    # 1. Generate subtle background white-noise WAV
    if cfg.enable_white_noise and cfg.noise_volume > 0.001 and audio_duration > 0.3:
        noise_path = out_dir / f"ambience_{cfg.noise_type}.wav"
        _, saved = synthesize_noise_bed(audio_duration, noise_type=cfg.noise_type, output_path=noise_path)
        cfg.noise_file_path = str(saved) if saved else None

    # 2. Generate reusable SFX WAV assets & schedule smart timeline events
    if not cfg.enable_sfx or cfg.sfx_volume <= 0.01:
        return cfg

    sfx_dir = out_dir / "sfx"
    sfx_cache: dict[str, tuple[float, Path]] = {}

    def _get_sfx_file(stype: str) -> tuple[float, Path]:
        if stype not in sfx_cache:
            _, dur, saved = synthesize_sfx(stype, output_path=sfx_dir / f"sfx_{stype}.wav")
            assert saved is not None
            sfx_cache[stype] = (dur, saved)
        return sfx_cache[stype]

    events: list[SoundEffectEvent] = []
    last_sfx_time = -10.0
    min_gap = cfg.sfx_min_gap_seconds

    def _add_event(stype: str, start_s: float, vol_scale: float = 1.0, force: bool = False) -> bool:
        nonlocal last_sfx_time
        st = max(0.0, round(start_s, 3))
        if st >= audio_duration - 0.15:
            return False
        if not force and (st - last_sfx_time) < min_gap:
            return False
        dur, path = _get_sfx_file(stype)
        events.append(
            SoundEffectEvent(
                id=f"sfx_{uuid.uuid4().hex[:8]}",
                sfx_type=stype,  # type: ignore[arg-type]
                label=SFX_LABELS.get(stype, stype),
                start=st,
                duration=min(dur, max(0.08, round(audio_duration - st, 3))),
                volume=round(max(0.05, min(1.2, cfg.sfx_volume * vol_scale)), 3),
                file_path=str(path),
            )
        )
        last_sfx_time = st
        return True

    # A) Opening Hook Impact at 0.0s
    if cfg.sfx_on_intro:
        _add_event("intro_boom", 0.0, vol_scale=0.95, force=True)

    # B) Engaging Whoosh / Transition SFX at key scene cuts (spaced cleanly so it never feels noisy)
    if cfg.sfx_on_cuts and clips:
        cut_times: list[float] = []
        # Transition out of opening thumbnail into Clip #1 gets a crisp whoosh!
        if opening_thumbnail and opening_thumbnail.enabled and opening_thumbnail.duration >= 0.4:
            cut_times.append(max(0.0, opening_thumbnail.duration - 0.12))
        for idx, c in enumerate(clips):
            if idx == 0:
                continue
            cut_times.append(max(0.0, c.target_start - 0.12))

        for k, ct in enumerate(cut_times):
            stype = "whoosh" if k % 2 == 0 else "whoosh_soft"
            _add_event(stype, ct, vol_scale=0.85 if stype == "whoosh" else 0.72)

    # C) Highlighted Japanese Subtitle Emphasis SFX (Chime on ！/？/hook words, Pop on fresh key lines)
    if cfg.sfx_on_sub_emphasis and subtitles:
        for idx, sub in enumerate(subtitles):
            if sub.start < 0.8:
                continue
            has_emphasis = any(m in sub.text for m in _JP_EMPHASIS_MARKERS)
            if has_emphasis:
                # Check distance from ALL existing events so it never clashes with a whoosh
                too_close = any(abs(e.start - sub.start) < max(1.6, min_gap * 0.75) for e in events)
                if not too_close:
                    _add_event("chime", sub.start, vol_scale=0.68, force=True)
            elif idx > 0 and idx % 4 == 0:
                too_close = any(abs(e.start - sub.start) < max(1.8, min_gap) for e in events)
                if not too_close:
                    _add_event("pop", sub.start, vol_scale=0.65, force=True)

    events.sort(key=lambda e: e.start)
    cfg.sfx_events = events
    return cfg


def render_combined_sfx_and_noise_bed(
    audio_design: AudioDesignConfig,
    total_duration: float,
    output_wav: Path,
) -> Optional[Path]:
    """
    Pre-mix the subtle background white-noise bed + all scheduled SFX events into a single
    44.1kHz stereo WAV track for clean, zero-ducking FFmpeg mixing with the Japanese voice MP3.
    """
    has_noise = bool(
        audio_design.enable_white_noise
        and audio_design.noise_volume > 0.001
        and audio_design.noise_file_path
        and Path(audio_design.noise_file_path).exists()
    )
    valid_events = [
        e
        for e in (audio_design.sfx_events or [])
        if audio_design.enable_sfx and e.file_path and Path(e.file_path).exists() and e.volume > 0.001
    ]
    if not has_noise and not valid_events:
        return None

    total_samples = max(SAMPLE_RATE, int(round(total_duration * SAMPLE_RATE)))
    mix = np.zeros((total_samples, 2), dtype=np.float32)

    if has_noise and audio_design.noise_file_path:
        noise = _read_stereo_wav(Path(audio_design.noise_file_path))
        copy_n = min(total_samples, len(noise))
        mix[:copy_n] += noise[:copy_n] * float(audio_design.noise_volume)

    loaded_cache: dict[str, np.ndarray] = {}
    for ev in valid_events:
        assert ev.file_path is not None
        if ev.file_path not in loaded_cache:
            loaded_cache[ev.file_path] = _read_stereo_wav(Path(ev.file_path))
        sfx_arr = loaded_cache[ev.file_path]
        start_idx = max(0, int(round(ev.start * SAMPLE_RATE)))
        if start_idx >= total_samples:
            continue
        end_idx = min(total_samples, start_idx + len(sfx_arr))
        mix[start_idx:end_idx] += sfx_arr[: end_idx - start_idx] * float(ev.volume)

    # Soft tanh safety limiter so overlapping SFX never clip
    mix = np.tanh(mix * 1.1) * 0.92
    return _write_stereo_wav(output_wav, mix)
