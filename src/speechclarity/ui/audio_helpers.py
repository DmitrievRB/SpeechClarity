"""Reusable DSP and audio preview helpers for the PySide6 UI layer."""

from __future__ import annotations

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
from speechclarity.dsp.filters import apply_fade, soft_limit
from speechclarity.dsp.mixer import build_ax_stimulus_pair, pan_mono_to_stereo, process_speech
from speechclarity.dsp.noise import compute_rms, generate_pink_noise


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


def _match_rms_to_reference(audio: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Scale audio so its RMS matches reference RMS while guaranteeing peak <= 1.0."""
    ref_rms = compute_rms(reference)
    cur_rms = compute_rms(audio)
    if ref_rms <= 1e-8 or cur_rms <= 1e-8:
        return soft_limit(audio, ceiling=1.0).astype(np.float32, copy=False)
    scaled = np.asarray(audio, dtype=np.float64) * (ref_rms / cur_rms)
    return soft_limit(scaled, ceiling=1.0).astype(np.float32, copy=False)


def render_enhancer_preview(
    speech_mono: np.ndarray,
    settings: SoundEnhancerSettings | None,
    *,
    corrected: bool = True,
    match_rms: bool = True,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Render 'before' or enhanced 'after' preview with optional honest RMS matching.

    When corrected=True and settings is provided, settings are auditioned with
    enabled=True so wizard previews work before global enable is toggled.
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
    if match_rms:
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
