"""Smart <8s Source Video Cutter with Excess-Trimming, Hardsub Cropping & Strict Anti-Repetition."""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import DEFAULT_MAX_CLIP_SECONDS, DEFAULT_MIN_CLIP_SECONDS, HARD_MAX_CLIP_SECONDS
from .media_utils import MediaInfo, probe_media
from .models import StyleTemplate, SubtitleEntry, TimelineClip
from .source_cleaner import SourceCropBox, detect_source_crop


@dataclass
class SourceSegmentCandidate:
    source_path: str
    source_name: str
    source_width: int
    source_height: int
    source_total_duration: float
    start: float
    end: float
    quality_score: float
    crop: SourceCropBox
    hist: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _analyze_source_video(
    video_path: Path,
    sample_fps: float = 2.0,
    remove_black_bars: bool = True,
    remove_source_subtitles: bool = True,
    min_bottom_sub_crop: float = 0.14,
    extra_top_crop: float = 0.0,
    extra_bottom_crop: float = 0.0,
    trim_intro_seconds: float = 0.0,
    trim_outro_seconds: float = 0.0,
    skip_static_excess: bool = True,
) -> tuple[MediaInfo, SourceCropBox, list[SourceSegmentCandidate]]:
    """
    Scan a source video to:
    1. Detect black bars & original hardcoded subtitles to crop out.
    2. Trim intro/outro excess, black/white fades, frozen/static title screens, and jarring cut edges.
    3. Compute visual HSV histograms for each clean segment to prevent visual repetition.
    """
    info = probe_media(video_path)
    if not info.has_video or info.duration <= 0.2:
        raise ValueError(f"Source video không hợp lệ hoặc quá ngắn: {video_path.name}")

    crop_box = detect_source_crop(
        video_path=video_path,
        remove_black_bars=remove_black_bars,
        remove_source_subtitles=remove_source_subtitles,
        min_bottom_sub_crop=min_bottom_sub_crop,
        extra_top_crop=extra_top_crop,
        extra_bottom_crop=extra_bottom_crop,
    )

    usable_start = 0.0
    usable_end = info.duration
    if trim_intro_seconds > 0 and info.duration > (trim_intro_seconds + 4.0):
        usable_start = min(trim_intro_seconds, info.duration * 0.25)
    if trim_outro_seconds > 0 and (usable_end - usable_start) > (trim_outro_seconds + 4.0):
        usable_end = max(usable_start + 3.0, info.duration - min(trim_outro_seconds, info.duration * 0.25))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được source video: {video_path.name}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or info.fps or 30.0)
    step = max(1, int(round(native_fps / sample_fps)))

    # (ts, luma, sharpness, hist_diff, motion_mad, hist)
    samples: list[tuple[float, float, float, float, float, np.ndarray]] = []
    prev_hist = None
    prev_gray = None
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            ts = frame_idx / native_fps if native_fps > 0 else 0.0
            if ts < usable_start - 0.05:
                frame_idx += 1
                continue
            if ts > usable_end + 0.05:
                break

            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            ry0 = int(sh * crop_box.top)
            ry1 = max(ry0 + 10, int(sh * (1.0 - crop_box.bottom)))
            rx0 = int(sw * crop_box.left)
            rx1 = max(rx0 + 10, int(sw * (1.0 - crop_box.right)))
            roi = small[ry0:ry1, rx0:rx1]

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            luma = float(np.mean(gray))
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            h_diff = (
                float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                if prev_hist is not None
                else 0.0
            )
            motion_mad = (
                float(np.mean(np.abs(gray.astype(np.float32) - prev_gray)))
                if prev_gray is not None and prev_gray.shape == gray.shape
                else 8.0
            )
            prev_hist = hist
            prev_gray = gray.astype(np.float32)
            samples.append((ts, luma, lap_var, h_diff, motion_mad, hist))
        frame_idx += 1

    cap.release()

    if len(samples) < 3:
        return info, crop_box, [
            SourceSegmentCandidate(
                source_path=info.path,
                source_name=video_path.name,
                source_width=info.width,
                source_height=info.height,
                source_total_duration=info.duration,
                start=round(usable_start, 3),
                end=round(usable_end, 3),
                quality_score=1.0,
                crop=crop_box,
                hist=samples[0][5] if samples else None,
            )
        ]

    # Mark static/frozen runs (e.g. still logo card / end screen / paused footage >= 1.5s)
    static_flags = [False] * len(samples)
    if skip_static_excess and len(samples) >= 6:
        static_run = 0
        for i, s in enumerate(samples):
            if s[4] < 1.2:
                static_run += 1
            else:
                if static_run >= 3:
                    for k in range(i - static_run, i):
                        static_flags[k] = True
                static_run = 0
        if static_run >= 3:
            for k in range(len(samples) - static_run, len(samples)):
                static_flags[k] = True
        if sum(static_flags) > len(samples) * 0.75:
            static_flags = [False] * len(samples)

    cut_indices = [0]
    for i in range(1, len(samples)):
        ts, luma, _sharp, h_diff, _mot, _h = samples[i]
        is_black_or_white = luma < 15.0 or luma > 245.0
        is_scene_cut = h_diff > 0.42
        is_static_edge = static_flags[i] != static_flags[i - 1]
        if is_scene_cut or is_black_or_white or is_static_edge:
            cut_indices.append(i)
    cut_indices.append(len(samples) - 1)

    candidates: list[SourceSegmentCandidate] = []
    prev_i = 0
    for cur_i in sorted(set(cut_indices)):
        if cur_i <= prev_i:
            prev_i = cur_i
            continue
        seg_indices = list(range(prev_i, cur_i + 1))
        seg_samples = [samples[k] for k in seg_indices]
        static_ratio = sum(1 for k in seg_indices if static_flags[k]) / max(1, len(seg_indices))
        valid_lumas = [s[1] for s in seg_samples if 15.0 <= s[1] <= 245.0]
        if static_ratio < 0.6 and len(valid_lumas) >= max(1, len(seg_samples) // 2):
            start_t = seg_samples[0][0]
            end_t = min(usable_end, seg_samples[-1][0] + (1.0 / sample_fps))
            if start_t > usable_start + 0.15:
                start_t = min(end_t, start_t + 0.18)
            if end_t < usable_end - 0.15:
                end_t = max(start_t, end_t - 0.18)

            if end_t - start_t >= 0.8:
                mean_sharp = float(np.mean([s[2] for s in seg_samples]))
                mean_luma = float(np.mean(valid_lumas))
                mean_motion = float(np.mean([s[4] for s in seg_samples]))
                luma_score = max(0.2, 1.0 - abs(mean_luma - 115.0) / 140.0)
                sharp_score = min(1.4, math.log1p(mean_sharp) / 4.5)
                motion_bonus = min(0.4, mean_motion / 25.0)
                q_score = round(0.45 * luma_score + 0.4 * sharp_score + motion_bonus, 3)

                # Representative histogram from middle of this clean segment
                mid_hist = seg_samples[len(seg_samples) // 2][5]
                candidates.append(
                    SourceSegmentCandidate(
                        source_path=info.path,
                        source_name=video_path.name,
                        source_width=info.width,
                        source_height=info.height,
                        source_total_duration=info.duration,
                        start=round(start_t, 3),
                        end=round(end_t, 3),
                        quality_score=q_score,
                        crop=crop_box,
                        hist=mid_hist,
                    )
                )
        prev_i = cur_i

    if not candidates:
        candidates.append(
            SourceSegmentCandidate(
                source_path=info.path,
                source_name=video_path.name,
                source_width=info.width,
                source_height=info.height,
                source_total_duration=info.duration,
                start=round(usable_start, 3),
                end=round(usable_end, 3),
                quality_score=0.75,
                crop=crop_box,
                hist=samples[len(samples) // 2][5] if samples else None,
            )
        )

    return info, crop_box, candidates


def plan_target_slot_durations(
    total_duration: float,
    template: StyleTemplate,
    max_clip_seconds: float = DEFAULT_MAX_CLIP_SECONDS,
    min_clip_seconds: float = DEFAULT_MIN_CLIP_SECONDS,
    subtitles: Optional[list[SubtitleEntry]] = None,
    align_to_subtitles: bool = True,
    time_offset: float = 0.0,
) -> list[float]:
    """
    Generate the sequence of output clip durations covering `total_duration`,
    following the learned reference video's cut rhythm while STRICTLY keeping
    every single slot < max_clip_seconds (< 8.0s).
    """
    hard_cap = min(float(max_clip_seconds), HARD_MAX_CLIP_SECONDS)
    if hard_cap >= 8.0:
        hard_cap = HARD_MAX_CLIP_SECONDS
    min_dur = max(0.5, min(float(min_clip_seconds), hard_cap - 0.5))

    if total_duration <= 0.1:
        return []
    if total_duration <= hard_cap:
        return [round(total_duration, 3)]

    raw_pattern = template.cut_durations or [template.avg_cut_duration or 3.5]
    pattern: list[float] = []
    for d in raw_pattern:
        val = float(d)
        if val <= 0.2:
            continue
        if val > hard_cap:
            pieces = int(math.ceil(val / hard_cap))
            piece_len = round(val / pieces, 3)
            for _ in range(pieces):
                pattern.append(min(hard_cap, max(min_dur, piece_len)))
        else:
            pattern.append(max(min_dur, min(hard_cap, round(val, 3))))

    if not pattern:
        pattern = [min(hard_cap, 3.5)]

    # Shift subtitle end timestamps relative to `time_offset` (e.g. after opening thumbnail)
    sub_ends = sorted(
        {
            round(s.end - time_offset, 3)
            for s in (subtitles or [])
            if 0.5 < (s.end - time_offset) < total_duration - 0.5
        }
    )

    slots: list[float] = []
    cursor = 0.0
    pat_idx = 0

    while cursor < total_duration - 0.02:
        remaining = round(total_duration - cursor, 3)
        if remaining <= hard_cap:
            if remaining < 0.7 and slots:
                if slots[-1] + remaining <= hard_cap:
                    slots[-1] = round(slots[-1] + remaining, 3)
                else:
                    combined = slots[-1] + remaining
                    first = min(hard_cap, round(combined / 2.0, 3))
                    second = round(combined - first, 3)
                    slots[-1] = first
                    slots.append(second)
            else:
                slots.append(remaining)
            break

        desired = pattern[pat_idx % len(pattern)]
        pat_idx += 1

        if remaining - desired < 0.8 and remaining <= hard_cap * 1.9:
            desired = round(remaining / 2.0, 3)

        target_end = cursor + desired

        if align_to_subtitles and sub_ends:
            nearby = [t for t in sub_ends if abs(t - target_end) <= 0.45]
            if nearby:
                best_t = min(nearby, key=lambda t: abs(t - target_end))
                snapped_dur = round(best_t - cursor, 3)
                if min_dur <= snapped_dur <= hard_cap and (total_duration - best_t) >= 0.7:
                    desired = snapped_dur

        desired = round(min(hard_cap, max(min_dur, desired)), 3)
        slots.append(desired)
        cursor = round(cursor + desired, 3)

    diff = round(total_duration - sum(slots), 3)
    if abs(diff) > 0.001 and slots:
        adjusted = round(slots[-1] + diff, 3)
        if 0.2 <= adjusted <= hard_cap:
            slots[-1] = adjusted
        elif adjusted > hard_cap:
            first_half = round(adjusted / 2.0, 3)
            second_half = round(adjusted - first_half, 3)
            slots[-1] = first_half
            slots.append(second_half)

    safe_slots: list[float] = []
    for s in slots:
        if s >= 8.0:
            pieces = int(math.ceil(s / hard_cap))
            part = round(s / pieces, 3)
            for k in range(pieces):
                safe_slots.append(round(s - part * (pieces - 1), 3) if k == pieces - 1 else part)
        elif s >= 0.06:
            safe_slots.append(round(s, 3))

    return safe_slots


def _visual_diversity_score(
    cand_hist: Optional[np.ndarray],
    picked_hists: list[Optional[np.ndarray]],
) -> float:
    """Measure how visually distinct a candidate is from recently & previously picked clips (0..1)."""
    if cand_hist is None or not picked_hists:
        return 0.65
    valid = [h for h in picked_hists if h is not None]
    if not valid:
        return 0.65
    recent = valid[-5:]
    min_recent = min(float(cv2.compareHist(cand_hist, h, cv2.HISTCMP_BHATTACHARYYA)) for h in recent)
    min_all = min(float(cv2.compareHist(cand_hist, h, cv2.HISTCMP_BHATTACHARYYA)) for h in valid)
    return 0.65 * min_recent + 0.35 * min_all


def _temporal_spread_score(
    cand: SourceSegmentCandidate,
    used_intervals_by_src: dict[str, list[tuple[float, float]]],
) -> float:
    """Reward picking from parts of the source video far away from already-used timestamps."""
    used = used_intervals_by_src.get(cand.source_path)
    if not used:
        return 1.0
    cand_mid = 0.5 * (cand.start + cand.end)
    min_dist = min(
        0.0 if (u0 <= cand_mid <= u1) else min(abs(cand_mid - u0), abs(cand_mid - u1))
        for (u0, u1) in used
    )
    scale = max(8.0, cand.source_total_duration * 0.25)
    return min(1.0, min_dist / scale)


def assemble_clips_under_8s(
    source_paths: list[str | Path],
    total_duration: float,
    template: StyleTemplate,
    max_clip_seconds: float = DEFAULT_MAX_CLIP_SECONDS,
    min_clip_seconds: float = DEFAULT_MIN_CLIP_SECONDS,
    subtitles: Optional[list[SubtitleEntry]] = None,
    align_to_subtitles: bool = True,
    source_audio_volume: float = 0.0,
    remove_black_bars: bool = True,
    remove_source_subtitles: bool = True,
    min_bottom_sub_crop: float = 0.14,
    extra_top_crop: float = 0.0,
    extra_bottom_crop: float = 0.0,
    trim_intro_seconds: float = 1.5,
    trim_outro_seconds: float = 2.0,
    skip_static_excess: bool = True,
    timeline_start_offset: float = 0.0,
) -> tuple[list[TimelineClip], list[str], list[str], dict[str, SourceCropBox], int]:
    """
    Build a complete TimelineClip sequence covering `[timeline_start_offset, total_duration]`:
    - Follows the learned Reference Video cut rhythm
    - Crops out black bars & original hardcoded subtitles from every source clip
    - Trims excess intro/outro, black/white fades, and static/frozen footage
    - STRONGLY prioritizes ZERO/minimal scene repetition via strict unused-interval pool,
      visual HSV diversity scoring, temporal spread, and smart slot adaptation before any reuse
    - STRICTLY enforces < 8.0s on EVERY single source cut.
    Returns: (clips, warnings, clean_notes, crop_map, repeated_clips_count)
    """
    if not source_paths:
        raise ValueError("Cần ít nhất 1 file source video để dựng.")

    hard_cap = min(float(max_clip_seconds), HARD_MAX_CLIP_SECONDS)
    if hard_cap >= 8.0:
        hard_cap = HARD_MAX_CLIP_SECONDS
    min_dur = max(0.6, min(float(min_clip_seconds), hard_cap - 0.4))

    effective_duration = max(0.0, round(total_duration - timeline_start_offset, 3))
    if effective_duration <= 0.1:
        return [], [], [], {}, 0

    warnings: list[str] = []
    clean_notes: list[str] = []
    crop_map: dict[str, SourceCropBox] = {}
    all_candidates: list[SourceSegmentCandidate] = []
    source_infos: dict[str, MediaInfo] = {}

    for sp in source_paths:
        p = Path(sp)
        info, crop_box, cands = _analyze_source_video(
            video_path=p,
            remove_black_bars=remove_black_bars,
            remove_source_subtitles=remove_source_subtitles,
            min_bottom_sub_crop=min_bottom_sub_crop,
            extra_top_crop=extra_top_crop,
            extra_bottom_crop=extra_bottom_crop,
            trim_intro_seconds=trim_intro_seconds,
            trim_outro_seconds=trim_outro_seconds,
            skip_static_excess=skip_static_excess,
        )
        source_infos[info.path] = info
        crop_map[info.path] = crop_box
        all_candidates.extend(cands)
        clean_notes.append(
            f"{p.name}: {crop_box.summary} "
            f"(trên {int(crop_box.top * 100)}%, dưới {int(crop_box.bottom * 100)}%, "
            f"trái {int(crop_box.left * 100)}%, phải {int(crop_box.right * 100)}%)"
        )

    total_source_usable = sum(c.duration for c in all_candidates)
    if total_source_usable < effective_duration:
        warnings.append(
            f"Tổng thời lượng source sạch sau khi cắt bỏ phần thừa ({total_source_usable:.1f}s) ngắn hơn phần video cần dựng ({effective_duration:.1f}s). "
            "Tool chỉ tái sử dụng ở mức tối thiểu bắt buộc và vẫn đảm bảo mỗi đoạn < 8 giây."
        )

    desired_slots = plan_target_slot_durations(
        total_duration=effective_duration,
        template=template,
        max_clip_seconds=hard_cap,
        min_clip_seconds=min_dur,
        subtitles=subtitles,
        align_to_subtitles=align_to_subtitles,
        time_offset=timeline_start_offset,
    )

    # Strict UNUSED pool: every consumed timestamp range is permanently removed from this pool
    unused_pool: list[SourceSegmentCandidate] = [
        SourceSegmentCandidate(
            source_path=c.source_path,
            source_name=c.source_name,
            source_width=c.source_width,
            source_height=c.source_height,
            source_total_duration=c.source_total_duration,
            start=c.start,
            end=c.end,
            quality_score=c.quality_score,
            crop=c.crop,
            hist=c.hist,
        )
        for c in all_candidates
        if c.duration >= 0.45
    ]

    # Immutable backup ONLY consulted if `unused_pool` has ZERO usable footage left
    backup_pool = [
        SourceSegmentCandidate(
            source_path=c.source_path,
            source_name=c.source_name,
            source_width=c.source_width,
            source_height=c.source_height,
            source_total_duration=c.source_total_duration,
            start=c.start,
            end=c.end,
            quality_score=c.quality_score,
            crop=c.crop,
            hist=c.hist,
        )
        for c in unused_pool
    ]

    clips: list[TimelineClip] = []
    target_cursor = round(timeline_start_offset, 3)
    target_end_total = round(total_duration, 3)
    last_source_path: Optional[str] = None
    multi_source = len(source_infos) > 1
    picked_hists: list[Optional[np.ndarray]] = []
    used_intervals_by_src: dict[str, list[tuple[float, float]]] = {}
    reuse_counts: dict[tuple[str, float], int] = {}
    repeated_clips_count = 0

    def _score_candidate(cand: SourceSegmentCandidate, prefer_diff_source: bool) -> float:
        src_bonus = 0.85 if (prefer_diff_source and multi_source and cand.source_path != last_source_path) else 0.0
        vis_div = _visual_diversity_score(cand.hist, picked_hists)
        temp_div = _temporal_spread_score(cand, used_intervals_by_src)
        return (1.35 * vis_div) + (1.05 * temp_div) + (0.45 * cand.quality_score) + src_bonus

    def _pick_best_index(pool: list[SourceSegmentCandidate], req_dur: float) -> Optional[int]:
        fitting = [i for i, c in enumerate(pool) if c.duration >= req_dur]
        if not fitting:
            return None
        return max(fitting, key=lambda i: _score_candidate(pool[i], prefer_diff_source=True))

    def _consume_from_pool(pool: list[SourceSegmentCandidate], idx: int, dur: float) -> tuple[SourceSegmentCandidate, float]:
        """Remove [src_start, src_start + dur] from pool[idx], preserving unused left/right remainders."""
        cand = pool.pop(idx)
        # If candidate is much longer than needed, take from a spread position rather than always colliding at start
        slack = cand.duration - dur
        if slack > 2.5 and used_intervals_by_src.get(cand.source_path):
            # Test 3 offsets (start, middle, end) and pick farthest from already-used timestamps
            offsets = [cand.start, cand.start + slack * 0.5, cand.end - dur]
            best_off = max(
                offsets,
                key=lambda st: _temporal_spread_score(
                    SourceSegmentCandidate(
                        source_path=cand.source_path,
                        source_name=cand.source_name,
                        source_width=cand.source_width,
                        source_height=cand.source_height,
                        source_total_duration=cand.source_total_duration,
                        start=st,
                        end=st + dur,
                        quality_score=cand.quality_score,
                        crop=cand.crop,
                        hist=cand.hist,
                    ),
                    used_intervals_by_src,
                ),
            )
            src_start = round(best_off, 3)
        else:
            src_start = round(cand.start, 3)

        src_end = round(src_start + dur, 3)
        margin = 0.6  # Safety gap so neighboring slices don't feel identical

        # Keep unused LEFT remainder if large enough
        if (src_start - margin) - cand.start >= min(min_dur, 1.0):
            pool.append(
                SourceSegmentCandidate(
                    source_path=cand.source_path,
                    source_name=cand.source_name,
                    source_width=cand.source_width,
                    source_height=cand.source_height,
                    source_total_duration=cand.source_total_duration,
                    start=cand.start,
                    end=round(src_start - margin, 3),
                    quality_score=cand.quality_score,
                    crop=cand.crop,
                    hist=cand.hist,
                )
            )
        # Keep unused RIGHT remainder if large enough
        if cand.end - (src_end + margin) >= min(min_dur, 1.0):
            pool.append(
                SourceSegmentCandidate(
                    source_path=cand.source_path,
                    source_name=cand.source_name,
                    source_width=cand.source_width,
                    source_height=cand.source_height,
                    source_total_duration=cand.source_total_duration,
                    start=round(src_end + margin, 3),
                    end=cand.end,
                    quality_score=cand.quality_score,
                    crop=cand.crop,
                    hist=cand.hist,
                )
            )
        return cand, src_start

    slot_idx = 0
    while target_cursor < target_end_total - 0.08:
        remaining = round(target_end_total - target_cursor, 3)
        if slot_idx < len(desired_slots):
            desired = min(hard_cap, remaining, desired_slots[slot_idx])
            slot_idx += 1
        else:
            desired = min(hard_cap, remaining, template.avg_cut_duration or 3.5)

        if remaining <= hard_cap and remaining < desired + 0.65:
            desired = remaining

        dur = round(min(hard_cap, max(0.25, desired)), 3)
        chosen_cand: Optional[SourceSegmentCandidate] = None
        src_start = 0.0
        src_dur = dur

        # --- PRIORITY 1: Exact fit from STRICT UNUSED pool (0% repetition!) ---
        idx = _pick_best_index(unused_pool, dur)
        if idx is not None:
            chosen_cand, src_start = _consume_from_pool(unused_pool, idx, dur)
            src_dur = dur
        else:
            # --- PRIORITY 2: Adapt slot duration to a FRESH UNUSED segment before EVER repeating! ---
            fresh_usable = [
                i for i, c in enumerate(unused_pool)
                if c.duration >= min(min_dur, remaining)
            ]
            if fresh_usable:
                # Pick the visually/temporally freshest unused clip and adapt duration to its clean length
                best_i = max(
                    fresh_usable,
                    key=lambda i: _score_candidate(unused_pool[i], prefer_diff_source=True)
                    + min(0.35, unused_pool[i].duration / hard_cap),
                )
                use_dur = round(min(hard_cap, remaining, unused_pool[best_i].duration), 3)
                chosen_cand, src_start = _consume_from_pool(unused_pool, best_i, use_dur)
                dur = use_dur
                src_dur = use_dur
            else:
                # --- PRIORITY 3: Source footage truly exhausted -> least-used, maximally distinct fallback ---
                repeated_clips_count += 1
                if not backup_pool:
                    break
                # Sort backup candidates by least times reused, then highest diversity
                fitting_bak = [c for c in backup_pool if c.duration >= dur]
                cand_list = fitting_bak if fitting_bak else backup_pool
                chosen_cand = max(
                    cand_list,
                    key=lambda c: (
                        -reuse_counts.get((c.source_path, c.start), 0) * 3.0
                        + _score_candidate(c, prefer_diff_source=True)
                    ),
                )
                reuse_k = reuse_counts.get((chosen_cand.source_path, chosen_cand.start), 0) + 1
                reuse_counts[(chosen_cand.source_path, chosen_cand.start)] = reuse_k
                src_dur = round(min(hard_cap, dur, chosen_cand.duration), 3)
                dur = src_dur
                slack = max(0.0, chosen_cand.duration - src_dur)
                shift = (reuse_k * 1.73) % (slack + 0.01) if slack > 0.3 else 0.0
                src_start = round(chosen_cand.start + shift, 3)

        if chosen_cand is None or dur < 0.08:
            break

        clips.append(
            TimelineClip(
                id=f"clip_{uuid.uuid4().hex[:8]}",
                order=len(clips) + 1,
                source_path=chosen_cand.source_path,
                source_name=chosen_cand.source_name,
                source_start=src_start,
                source_duration=src_dur,
                target_start=target_cursor,
                target_duration=dur,
                speed=1.0,
                source_width=chosen_cand.source_width,
                source_height=chosen_cand.source_height,
                volume=source_audio_volume,
                quality_score=chosen_cand.quality_score,
                crop_top=chosen_cand.crop.top,
                crop_bottom=chosen_cand.crop.bottom,
                crop_left=chosen_cand.crop.left,
                crop_right=chosen_cand.crop.right,
            )
        )
        used_intervals_by_src.setdefault(chosen_cand.source_path, []).append((src_start, src_start + src_dur))
        picked_hists.append(chosen_cand.hist)
        last_source_path = chosen_cand.source_path
        target_cursor = round(target_cursor + dur, 3)

    return clips, warnings, clean_notes, crop_map, repeated_clips_count
