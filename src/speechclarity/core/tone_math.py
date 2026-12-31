"""Pure-Python tone synthesis, ISO 226 offsets, and half-gain profile math (no Qt)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Literal

import numpy as np

from speechclarity.config import DEFAULT_BANDS_HZ, DEFAULT_HEADPHONES_MODEL, SAMPLE_RATE_HZ
from speechclarity.domain.models import (
    BandResult,
    EarChannel,
    EarMode,
    HearingProfile,
    ProfileExportSettings,
    ProfileMetrics,
)
from speechclarity.dsp.filters import apply_fade, soft_limit
from speechclarity.dsp.mixer import pan_mono_to_stereo

# Approximate ISO 226 / ISO 389-8 RETSPL threshold offsets (dB relative to 1000 Hz)
# so normal hearing yields ~0 dB across bands instead of over-boosting 2-4 kHz.
ISO226_OFFSET_DB: dict[int, float] = {
    500: 4.0,
    1000: 0.0,
    2000: -1.5,
    3000: -4.0,
    4000: -3.5,
    6000: 3.0,
    8000: 8.0,
}

HALF_GAIN_FACTOR = 0.5
MAX_HALF_GAIN_DB = 12.0


def half_gain_from_loss_db(loss_db: float) -> float:
    """Compute half-gain EQ boost (0.0..+12.0 dB) with zero artificial cut."""
    if loss_db <= 0.0:
        return 0.0
    return round(min(MAX_HALF_GAIN_DB, float(loss_db) * HALF_GAIN_FACTOR), 1)


def generate_pulsed_tone(
    freq_hz: int,
    level_dbfs: float,
    *,
    ear: EarChannel,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    pulse_duration_sec: float = 0.18,
    pulse_gap_sec: float = 0.08,
    pulse_count: int = 3,
    fade_ms: float = 20.0,
    pre_delay_sec: float = 0.0,
) -> np.ndarray:
    """Generate a smooth pulsed sine tone panned strictly to the requested ear."""
    pulse_len = max(1, int(round(pulse_duration_sec * sample_rate_hz)))
    gap_len = max(0, int(round(pulse_gap_sec * sample_rate_hz)))
    lead_len = max(0, int(round(max(0.0, pre_delay_sec) * sample_rate_hz)))
    t = np.arange(pulse_len, dtype=np.float64) / float(sample_rate_hz)
    amp = 10.0 ** (float(level_dbfs) / 20.0)
    pulse = apply_fade(
        amp * np.sin(2.0 * np.pi * float(freq_hz) * t),
        fade_ms=fade_ms,
        sample_rate_hz=sample_rate_hz,
    )
    gap = np.zeros(gap_len, dtype=np.float64)
    chunks: list[np.ndarray] = []
    if lead_len > 0:
        chunks.append(np.zeros(lead_len, dtype=np.float64))
    for idx in range(max(1, pulse_count)):
        if idx > 0 and gap.size > 0:
            chunks.append(gap)
        chunks.append(pulse)
    mono = soft_limit(np.concatenate(chunks), ceiling=1.0)
    return pan_mono_to_stereo(mono, ear=ear)


def generate_silence_prompt(
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    pulse_duration_sec: float = 0.18,
    pulse_gap_sec: float = 0.08,
    pulse_count: int = 3,
    pre_delay_sec: float = 0.0,
) -> np.ndarray:
    """Generate exact-zero stereo audio matching a pulsed tone's duration plus delay."""
    pulse_len = max(1, int(round(pulse_duration_sec * sample_rate_hz)))
    gap_len = max(0, int(round(pulse_gap_sec * sample_rate_hz)))
    lead_len = max(0, int(round(max(0.0, pre_delay_sec) * sample_rate_hz)))
    count = max(1, pulse_count)
    total = lead_len + count * pulse_len + (count - 1) * gap_len
    return np.zeros((total, 2), dtype=np.float32)


def build_half_gain_profile(
    thresholds_dbfs: Mapping[tuple[EarChannel, int], float],
    *,
    ears: list[EarChannel],
    bands_hz: tuple[int, ...],
    ear_mode: EarMode,
    headphones_model: str = DEFAULT_HEADPHONES_MODEL,
    false_alarm_rate: float | None = None,
    confidence_score: float = 1.0,
) -> HearingProfile:
    """Assemble HearingProfile using ISO 226 offsets and pure half-gain without cuts.

    Uses the median adjusted threshold of the better ear as the 0 dB reference so
    both normal hearing (~0 dB everywhere) and asymmetric L/R losses receive exact
    half-gain boosts without artificially attenuating healthy bands.
    """
    adjusted_dbfs: dict[tuple[EarChannel, int], float] = {
        (ear, band_hz): float(thresholds_dbfs[(ear, band_hz)])
        - ISO226_OFFSET_DB.get(band_hz, 0.0)
        for ear in ears
        for band_hz in bands_hz
        if (ear, band_hz) in thresholds_dbfs
    }

    ear_medians = [
        float(np.median(vals))
        for ear in ears
        if (
            vals := [
                adjusted_dbfs[(ear, band_hz)]
                for band_hz in bands_hz
                if (ear, band_hz) in adjusted_dbfs
            ]
        )
    ]
    ref_dbfs = min(ear_medians) if ear_medians else 0.0

    bands: list[BandResult] = []
    for ear in ears:
        ear_items = [
            (band_hz, adjusted_dbfs[(ear, band_hz)])
            for band_hz in bands_hz
            if (ear, band_hz) in adjusted_dbfs
        ]
        if not ear_items:
            continue
        best_dbfs = min(adj for _hz, adj in ear_items)
        target_ears: list[Literal["left", "right"]] = (
            ["left", "right"] if ear == "binaural" else [ear]
        )
        for band_hz, adj in sorted(ear_items, key=lambda item: item[0]):
            rel_thr = round(max(0.0, adj - best_dbfs), 1)
            gain = half_gain_from_loss_db(adj - ref_dbfs)
            for target_ear in target_ears:
                bands.append(
                    BandResult(
                        band_hz=band_hz,
                        ear=target_ear,
                        voice_gender="combined",
                        threshold_db=rel_thr,
                        recommended_gain_db=gain,
                    )
                )

    return HearingProfile(
        timestamp=datetime.now(UTC),
        headphones_model=headphones_model.strip() or DEFAULT_HEADPHONES_MODEL,
        settings=ProfileExportSettings(
            telephone_filter_300_3400hz=False,
            ear_mode=ear_mode,
        ),
        metrics=ProfileMetrics(
            din_srt_db_snr=None,
            confidence_score=max(0.0, min(1.0, round(float(confidence_score), 2))),
            false_alarm_rate=false_alarm_rate,
        ),
        bands=bands,
    )


def build_profile_from_audiogram(
    left_hl_db: Mapping[int, float],
    right_hl_db: Mapping[int, float],
    *,
    headphones_model: str = DEFAULT_HEADPHONES_MODEL,
) -> HearingProfile:
    """Convert clinical audiogram thresholds (dB HL) into a half-gain HearingProfile."""
    bands: list[BandResult] = []
    for ear, source in (("left", left_hl_db), ("right", right_hl_db)):
        for band_hz in DEFAULT_BANDS_HZ:
            raw_hl = float(source.get(band_hz, 0.0))
            clamped_hl = max(-10.0, min(120.0, raw_hl))
            bands.append(
                BandResult(
                    band_hz=band_hz,
                    ear=ear,  # type: ignore[arg-type]
                    voice_gender="combined",
                    threshold_db=round(clamped_hl, 1),
                    recommended_gain_db=half_gain_from_loss_db(clamped_hl),
                )
            )
    return HearingProfile(
        timestamp=datetime.now(UTC),
        headphones_model=headphones_model.strip() or DEFAULT_HEADPHONES_MODEL,
        settings=ProfileExportSettings(
            telephone_filter_300_3400hz=False,
            ear_mode="separate",
        ),
        metrics=ProfileMetrics(
            din_srt_db_snr=None,
            confidence_score=1.0,
            false_alarm_rate=None,
        ),
        bands=bands,
    )
