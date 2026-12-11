"""Pydantic models shared across AutoEdit Studio."""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

from .config import DEFAULT_MAX_CLIP_SECONDS, HARD_MAX_CLIP_SECONDS


class SubtitleStyle(BaseModel):
    font_family: str = "Yu Gothic"
    capcut_font_path: str = ""
    font_size: float = Field(default=9.0, ge=3.0, le=28.0)  # CapCut font size units (~5-14)
    color_hex: str = "#FFFFFF"
    stroke_color_hex: str = "#000000"
    stroke_width: float = Field(default=3.0, ge=0.0, le=12.0)
    bg_enabled: bool = False
    bg_color_hex: str = "#000000"
    bg_alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    # 0.0 = very top, 0.5 = center, 0.8 = lower third (CapCut y = 1.0 - 2*ratio)
    position_y_ratio: float = Field(default=0.78, ge=0.05, le=0.95)
    alignment: Literal["center", "left", "right"] = "center"
    bold: bool = True
    max_chars_per_line: int = Field(default=16, ge=5, le=42)
    max_lines: int = Field(default=2, ge=1, le=2)
    max_cue_duration: float = Field(default=4.0, ge=1.0, le=8.0)


class StyleTemplate(BaseModel):
    id: str
    name: str
    source_type: Literal["reference_video", "capcut_draft", "custom"] = "reference_video"
    source_name: str = ""
    created_at: str = ""
    width: int = 1080
    height: int = 1920
    fps: float = 30.0
    aspect_ratio: str = "9:16"
    reference_duration: float = 0.0
    cut_durations: list[float] = Field(default_factory=list)
    avg_cut_duration: float = 3.2
    min_cut_duration: float = 1.5
    max_cut_duration: float = 6.5
    std_cut_duration: float = 1.0
    transition_style: Literal["hard_cut", "crossfade", "dip_black"] = "hard_cut"
    transition_duration: float = 0.0
    subtitle_style: SubtitleStyle = Field(default_factory=SubtitleStyle)
    preview_thumbnail: Optional[str] = None
    notes: str = ""


class SubtitleWord(BaseModel):
    start: float
    end: float
    text: str


class SubtitleEntry(BaseModel):
    index: int
    start: float
    end: float
    text: str
    words: list[SubtitleWord] = Field(default_factory=list)


class TimelineClip(BaseModel):
    id: str
    order: int
    source_path: str
    source_name: str
    source_start: float
    source_duration: float
    target_start: float
    target_duration: float
    speed: float = 1.0
    source_width: int = 0
    source_height: int = 0
    volume: float = 0.0
    quality_score: float = 1.0
    # Normalized margins cropped off the source frame (0.0..0.45) to remove black bars & original hardsubs
    crop_top: float = Field(default=0.0, ge=0.0, le=0.4)
    crop_bottom: float = Field(default=0.0, ge=0.0, le=0.45)
    crop_left: float = Field(default=0.0, ge=0.0, le=0.35)
    crop_right: float = Field(default=0.0, ge=0.0, le=0.35)

    @field_validator("source_duration", "target_duration")
    @classmethod
    def enforce_under_8s(cls, v: float) -> float:
        if v >= 8.0:
            raise ValueError(f"Mỗi đoạn cắt phải nhỏ hơn 8 giây (nhận {v:.3f}s)")
        if v <= 0.05:
            raise ValueError(f"Độ dài đoạn cắt quá ngắn ({v:.3f}s)")
        return round(v, 3)


class OpeningThumbnailConfig(BaseModel):
    enabled: bool = True
    duration: float = Field(default=1.2, ge=0.3, le=4.0)
    source_image_path: Optional[str] = None
    bg_image_path: Optional[str] = None
    card_image_path: Optional[str] = None
    title_text: str = ""
    title_color_hex: str = "#FFE600"
    stroke_color_hex: str = "#000000"
    style_preset: Literal["hook_banner", "cinema_center", "clean_image"] = "hook_banner"


class SoundEffectEvent(BaseModel):
    id: str
    sfx_type: Literal["intro_boom", "whoosh", "whoosh_soft", "pop", "chime", "riser"]
    label: str
    start: float  # seconds on timeline
    duration: float
    volume: float = Field(default=0.45, ge=0.0, le=1.5)
    file_path: Optional[str] = None


class AudioDesignConfig(BaseModel):
    enable_white_noise: bool = True
    noise_type: Literal["soft_white", "pink_warm", "soft_rain", "vinyl_crackle"] = "soft_white"
    noise_volume: float = Field(default=0.08, ge=0.0, le=0.40)  # subtle background bed (~ -22 to -30 dB)
    noise_file_path: Optional[str] = None

    enable_sfx: bool = True
    sfx_volume: float = Field(default=0.45, ge=0.0, le=1.2)
    sfx_on_intro: bool = True
    sfx_on_cuts: bool = True
    sfx_on_sub_emphasis: bool = True
    sfx_min_gap_seconds: float = Field(default=2.8, ge=1.0, le=12.0)
    sfx_events: list[SoundEffectEvent] = Field(default_factory=list)


class TimelinePlan(BaseModel):
    job_id: str
    project_name: str
    template_id: str
    template_name: str
    width: int
    height: int
    fps: float
    audio_path: str
    audio_name: str
    audio_duration: float
    max_clip_seconds: float = Field(default=DEFAULT_MAX_CLIP_SECONDS, gt=0.5, le=HARD_MAX_CLIP_SECONDS)
    opening_thumbnail: Optional[OpeningThumbnailConfig] = None
    audio_design: Optional[AudioDesignConfig] = None
    clips: list[TimelineClip] = Field(default_factory=list)
    subtitles: list[SubtitleEntry] = Field(default_factory=list)
    subtitle_style: SubtitleStyle = Field(default_factory=SubtitleStyle)
    transition_style: Literal["hard_cut", "crossfade", "dip_black"] = "hard_cut"
    transition_duration: float = 0.0
    created_at: str = ""
    capcut_draft_path: Optional[str] = None
    rendered_mp4_path: Optional[str] = None
    srt_path: Optional[str] = None
    status: str = "ready"
    warnings: list[str] = Field(default_factory=list)
    clean_notes: list[str] = Field(default_factory=list)
    repeated_clips_count: int = 0
