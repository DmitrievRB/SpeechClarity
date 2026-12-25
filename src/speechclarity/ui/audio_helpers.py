"""Reusable DSP and audio preview helpers for the PySide6 UI layer."""

from __future__ import annotations

from typing import Literal

import numpy as np

from speechclarity.config import FADE_MS, HEADROOM_DBFS, SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import (
    EarChannel,
    HearingProfile,
    SoundEnhancerSettings,
    Stimulus,
)
from speechclarity.dsp.enhancer import apply_enhancer
from speechclarity.dsp.filters import apply_fade, bandpass_filter, soft_limit
from speechclarity.dsp.mixer import build_ax_stimulus_pair, pan_mono_to_stereo, process_speech
from speechclarity.dsp.noise import compute_rms, generate_pink_noise

PreviewMatchMode = Literal["none", "midband", "peak_loud", "rms"]


def build_practice_pair_audio(
    repository: StimulusRepository | None,
    *,
    is_same: bool,
    telephone_filter: bool,
    rng: np.random.Generator,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, int]:
    """Build a practice AX pair using dataset stimuli or a fallback tone pair."""
    sr = repository.sample_rate_hz if repository is not None else sample_rate_hz
    if repository is not None and repository.available_bands():
        band = repository.available_bands()[0]
        stim_a, stim_b = repository.pick_ax_pair(
            band, "female", is_same_pair=is_same, rng=rng
        )
        audio = build_ax_stimulus_pair(
            repository.load_audio(stim_a.id),
            repository.load_audio(stim_b.id),
            sample_rate_hz=sr,
            telephone_filter=telephone_filter,
            ear="binaural",
            rng=rng,
        )
        return audio, sr
    t = np.arange(int(0.35 * sr), dtype=np.float64) / sr
    tone_a = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    tone_b = tone_a if is_same else 0.25 * np.sin(2.0 * np.pi * 1350.0 * t)
    return build_ax_stimulus_pair(tone_a, tone_b, sample_rate_hz=sr, ear="binaural"), sr


def build_channel_check_audio(
    ear: EarChannel,
    repository: StimulusRepository | None = None,
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Build a short safe speech or tone buffer routed strictly to the requested ear."""
    sr = repository.sample_rate_hz if repository is not None else sample_rate_hz
    mono = _pick_short_speech_or_tone(repository, sample_rate_hz=sr)
    return process_speech(
        mono,
        sample_rate_hz=sr,
        preamp_mode="fixed_headroom",
        headroom_dbfs=-6.0,
        ear=ear,
        fade_ms=FADE_MS,
    )


def build_comfort_speech_audio(
    repository: StimulusRepository | None = None,
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Build a binaural comfort-check speech sample."""
    sr = repository.sample_rate_hz if repository is not None else sample_rate_hz
    if repository is not None:
        previews = repository.manifest.by_type("preview")
        if previews:
            mono = repository.load_audio(previews[0].id)
            return process_speech(
                mono,
                sample_rate_hz=sr,
                preamp_mode="fixed_headroom",
                headroom_dbfs=HEADROOM_DBFS,
                ear="binaural",
                fade_ms=FADE_MS,
            )
    return build_channel_check_audio("binaural", repository, sample_rate_hz=sr)


def build_comfort_noise_audio(
    *,
    duration_sec: float = 2.0,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    level_dbfs: float = -24.0,
    seed: int = 101,
) -> np.ndarray:
    """Build a smooth fade-in/fade-out pink noise buffer for comfort check."""
    num_samples = max(1, int(round(duration_sec * sample_rate_hz)))
    rng = np.random.default_rng(seed)
    noise = generate_pink_noise(num_samples, sample_rate_hz=sample_rate_hz, rng=rng)
    peak = float(np.max(np.abs(noise))) if noise.size else 1.0
    if peak > 0.0:
        noise = noise / peak
    scale = 10.0 ** (level_dbfs / 20.0)
    shaped = apply_fade(noise * scale, fade_ms=max(FADE_MS, 25.0), sample_rate_hz=sample_rate_hz)
    limited = soft_limit(shaped, ceiling=1.0)
    return pan_mono_to_stereo(limited, ear="binaural")


def list_preview_stimuli(
    repository: StimulusRepository | None,
    *,
    min_per_gender: int = 5,
) -> list[Stimulus]:
    """Return all preview phrases balanced across genders, supplementing if scarce."""
    if repository is None:
        return []
    previews = repository.manifest.by_type("preview")
    result = list(previews)
    seen_ids = {s.id for s in result}
    for gender in ("female", "male"):
        existing_for_gender = sum(1 for s in result if s.voice_gender == gender)
        needed = max(0, min_per_gender - existing_for_gender)
        if needed == 0:
            continue
        candidates = [
            s
            for s in repository.manifest.stimuli
            if s.voice_gender == gender
            and s.id not in seen_ids
            and s.test_type in ("minimal_pair", "digit")
        ]
        # Prefer diverse high-frequency consonant minimal pairs first, then digits.
        candidates.sort(
            key=lambda s: (
                0 if s.test_type == "minimal_pair" else 1,
                -(s.freq_band_hz or 0),
                s.id,
            )
        )
        picked: list[Stimulus] = []
        used_groups: set[str] = set()
        for stim in candidates:
            group_key = stim.pair_group or stim.id
            if group_key in used_groups:
                continue
            picked.append(stim)
            used_groups.add(group_key)
            if len(picked) >= needed:
                break
        if len(picked) < needed:
            picked_ids = {s.id for s in picked}
            for stim in candidates:
                if stim.id in picked_ids:
                    continue
                picked.append(stim)
                if len(picked) >= needed:
                    break
        for stim in picked:
            result.append(stim)
            seen_ids.add(stim.id)
    if result:
        return result
    return repository.manifest.stimuli[:4]


def list_clarity_stimuli(
    repository: StimulusRepository | None,
    *,
    max_pairs: int = 8,
) -> list[Stimulus]:
    """Return balanced preview phrases supplemented with short sibilant minimal pairs."""
    if repository is None:
        return []
    result = list_preview_stimuli(repository)
    seen_ids = {s.id for s in result}
    sibilants = [
        s
        for s in repository.manifest.stimuli
        if s.id not in seen_ids
        and s.test_type in ("minimal_pair", "logatome")
        and (s.freq_band_hz or 0) >= 3000
    ]
    sibilants.sort(key=lambda s: (-(s.freq_band_hz or 0), s.voice_gender, s.id))
    added = 0
    for stim in sibilants:
        result.append(stim)
        seen_ids.add(stim.id)
        added += 1
        if added >= max_pairs:
            break
    return result


def build_dynamic_preview_audio(
    speech_mono: np.ndarray,
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    quiet_attenuation_db: float = -12.0,
    gap_sec: float = 0.25,
) -> np.ndarray:
    """Concatenate a phrase with a quieter copy to make WDRC behavior clearly audible."""
    mono = np.asarray(speech_mono, dtype=np.float64)
    if mono.size == 0:
        return mono.copy()
    gap = np.zeros(max(0, int(round(gap_sec * sample_rate_hz))), dtype=np.float64)
    quiet = mono * (10.0 ** (float(quiet_attenuation_db) / 20.0))
    return np.concatenate((mono, gap, quiet))


def _match_rms_to_reference(audio: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Scale audio so its RMS matches reference RMS while guaranteeing peak <= 1.0."""
    ref_rms = compute_rms(reference)
    cur_rms = compute_rms(audio)
    if ref_rms <= 1e-8 or cur_rms <= 1e-8:
        return soft_limit(audio, ceiling=1.0).astype(np.float32, copy=False)
    scaled = np.asarray(audio, dtype=np.float64) * (ref_rms / cur_rms)
    return soft_limit(scaled, ceiling=1.0).astype(np.float32, copy=False)


def _midband_rms(audio: np.ndarray, sample_rate_hz: int) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    mid = bandpass_filter(mono, lowcut_hz=300.0, highcut_hz=2000.0, sample_rate_hz=sample_rate_hz)
    return compute_rms(mid)


def _match_midband_rms(
    audio: np.ndarray, reference: np.ndarray, sample_rate_hz: int
) -> np.ndarray:
    """Match vowel/midband (300-2000 Hz) RMS so HF clarity boost remains honestly audible."""
    ref_rms = _midband_rms(reference, sample_rate_hz)
    cur_rms = _midband_rms(audio, sample_rate_hz)
    if ref_rms <= 1e-8 or cur_rms <= 1e-8:
        return soft_limit(audio, ceiling=1.0).astype(np.float32, copy=False)
    scaled = np.asarray(audio, dtype=np.float64) * (ref_rms / cur_rms)
    return soft_limit(scaled, ceiling=1.0).astype(np.float32, copy=False)


def _loud_percentile_rms(audio: np.ndarray, sample_rate_hz: int) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    win = max(1, int(round(0.05 * sample_rate_hz)))
    n_frames = mono.size // win
    if n_frames == 0:
        return compute_rms(mono)
    frames = mono[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    peak_frame = float(np.max(frame_rms))
    if peak_frame <= 1e-8:
        return 0.0
    active = frame_rms[frame_rms >= peak_frame * 0.05]
    return float(np.percentile(active, 90)) if active.size > 0 else peak_frame


def _match_peak_loud(
    audio: np.ndarray, reference: np.ndarray, sample_rate_hz: int
) -> np.ndarray:
    """Match 90th-percentile active frame RMS so loud parts stay level while quiet parts rise."""
    ref_level = _loud_percentile_rms(reference, sample_rate_hz)
    cur_level = _loud_percentile_rms(audio, sample_rate_hz)
    if ref_level <= 1e-8 or cur_level <= 1e-8:
        return soft_limit(audio, ceiling=1.0).astype(np.float32, copy=False)
    scaled = np.asarray(audio, dtype=np.float64) * (ref_level / cur_level)
    return soft_limit(scaled, ceiling=1.0).astype(np.float32, copy=False)


def render_enhancer_preview(
    speech_mono: np.ndarray,
    settings: SoundEnhancerSettings | None,
    *,
    corrected: bool = True,
    match_rms: bool = True,
    match_mode: PreviewMatchMode | None = None,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Render 'before' or enhanced stereo (N, 2) 'after' preview with honest matching.

    When match_mode is omitted, falls back to 'rms' when match_rms=True else 'none'.
    """
    before = process_speech(
        speech_mono,
        sample_rate_hz=sample_rate_hz,
        preamp_mode="fixed_headroom",
        headroom_dbfs=-6.0,
        ear="binaural",
        fade_ms=FADE_MS,
    )
    if not corrected or settings is None:
        return before

    active = settings if settings.enabled else settings.model_copy(update={"enabled": True})
    enhanced = apply_enhancer(before, active, sample_rate_hz=sample_rate_hz)
    mode: PreviewMatchMode = (
        match_mode if match_mode is not None else ("rms" if match_rms else "none")
    )
    if mode == "midband":
        return _match_midband_rms(enhanced, before, sample_rate_hz)
    if mode == "peak_loud":
        return _match_peak_loud(enhanced, before, sample_rate_hz)
    if mode == "rms":
        return _match_rms_to_reference(enhanced, before)
    return soft_limit(enhanced, ceiling=1.0).astype(np.float32, copy=False)


def render_before_after_audio(
    speech_mono: np.ndarray,
    profile: HearingProfile | None,
    *,
    corrected: bool,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Render preview speech ('before') or RMS-matched EQ profile ('after')."""
    if not corrected or profile is None or not profile.bands:
        return render_enhancer_preview(
            speech_mono,
            None,
            corrected=False,
            sample_rate_hz=sample_rate_hz,
        )
    settings = SoundEnhancerSettings.from_hearing_profile(profile, enabled=True)
    return render_enhancer_preview(
        speech_mono,
        settings,
        corrected=True,
        match_rms=True,
        sample_rate_hz=sample_rate_hz,
    )


def _pick_short_speech_or_tone(
    repository: StimulusRepository | None,
    *,
    sample_rate_hz: int,
) -> np.ndarray:
    if repository is not None and repository.manifest.stimuli:
        digits = repository.manifest.by_type("digit")
        stim = digits[0] if digits else repository.manifest.stimuli[0]
        return repository.load_audio(stim.id)
    duration = 0.6
    t = np.arange(int(round(duration * sample_rate_hz)), dtype=np.float64) / sample_rate_hz
    return 0.5 * np.sin(2.0 * np.pi * 880.0 * t)
