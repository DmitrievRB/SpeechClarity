"""DSP mixing pipeline: filters, EQ, headroom/preamp, pink noise, limiter, L/R pan."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from speechclarity.config import AX_GAP_SEC, FADE_MS, HEADROOM_DBFS, SAMPLE_RATE_HZ
from speechclarity.domain.models import EarChannel
from speechclarity.dsp.filters import apply_eq_bands, apply_fade, bandpass_filter, soft_limit
from speechclarity.dsp.noise import generate_pink_noise, scale_noise_to_snr

PreampMode = Literal["fixed_headroom", "auto_preamp"]


def _as_mono_float64(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 1:
        return x[:, 0].copy()
    if x.ndim != 1:
        raise ValueError(f"Expected 1D mono signal, got shape {x.shape}")
    return x.copy()


def load_wav_mono(path: Path | str, expected_sample_rate_hz: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """Load a WAV file as 1D float64 mono samples, validating sample rate."""
    data, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if sr != expected_sample_rate_hz:
        raise ValueError(f"Expected sample rate {expected_sample_rate_hz} Hz, got {sr} Hz")
    if data.shape[1] == 1:
        return np.asarray(data[:, 0], dtype=np.float64)
    return np.asarray(np.mean(data, axis=1), dtype=np.float64)


def pan_mono_to_stereo(mono: np.ndarray, ear: EarChannel = "binaural") -> np.ndarray:
    """Route mono signal strictly to left, right, or both channels as float32 (N, 2)."""
    x = _as_mono_float64(mono)
    stereo = np.zeros((x.shape[0], 2), dtype=np.float32)
    x32 = x.astype(np.float32, copy=False)
    if ear == "left":
        stereo[:, 0] = x32
    elif ear == "right":
        stereo[:, 1] = x32
    elif ear == "binaural":
        stereo[:, 0] = x32
        stereo[:, 1] = x32
    else:
        raise ValueError(f"Unsupported ear channel: {ear}")
    return np.clip(stereo, -1.0, 1.0)


def _apply_preamp(
    samples: np.ndarray,
    eq_gains_db: Mapping[int | float, float] | None,
    preamp_mode: PreampMode,
    headroom_dbfs: float,
) -> np.ndarray:
    if preamp_mode == "fixed_headroom":
        gain_linear = 10.0 ** (headroom_dbfs / 20.0)
        return samples * gain_linear
    if preamp_mode == "auto_preamp":
        max_boost_db = max((float(g) for g in (eq_gains_db or {}).values() if g > 0.0), default=0.0)
        gain_linear = 10.0 ** (-max_boost_db / 20.0)
        return samples * gain_linear
    raise ValueError(f"Unsupported preamp_mode: {preamp_mode}")


def _shape_speech(
    speech: np.ndarray,
    *,
    sample_rate_hz: int,
    telephone_filter: bool,
    eq_gains_db: Mapping[int | float, float] | None,
    eq_q: float,
    preamp_mode: PreampMode,
    headroom_dbfs: float,
) -> np.ndarray:
    x = _as_mono_float64(speech)
    if telephone_filter:
        x = bandpass_filter(x, sample_rate_hz=sample_rate_hz)
    if eq_gains_db:
        x = apply_eq_bands(x, eq_gains_db, q=eq_q, sample_rate_hz=sample_rate_hz)
    return _apply_preamp(
        x,
        eq_gains_db=eq_gains_db,
        preamp_mode=preamp_mode,
        headroom_dbfs=headroom_dbfs,
    )


def process_speech(
    speech: np.ndarray,
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    telephone_filter: bool = False,
    eq_gains_db: Mapping[int | float, float] | None = None,
    eq_q: float = 1.414,
    preamp_mode: PreampMode = "fixed_headroom",
    headroom_dbfs: float = HEADROOM_DBFS,
    snr_db: float | None = None,
    ear: EarChannel = "binaural",
    fade_ms: float = FADE_MS,
    soft_limiter_ceiling: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Run full DSP chain and return clipped-safe float32 stereo (N, 2) output."""
    x = _shape_speech(
        speech,
        sample_rate_hz=sample_rate_hz,
        telephone_filter=telephone_filter,
        eq_gains_db=eq_gains_db,
        eq_q=eq_q,
        preamp_mode=preamp_mode,
        headroom_dbfs=headroom_dbfs,
    )
    if snr_db is not None and x.size > 0:
        noise = generate_pink_noise(x.shape[0], sample_rate_hz=sample_rate_hz, rng=rng)
        x = x + scale_noise_to_snr(x, noise, snr_db)

    x = apply_fade(x, fade_ms=fade_ms, sample_rate_hz=sample_rate_hz)
    x = soft_limit(x, ceiling=soft_limiter_ceiling)
    return pan_mono_to_stereo(x, ear=ear)


def build_ax_stimulus_pair(
    speech_a: np.ndarray,
    speech_b: np.ndarray,
    *,
    gap_sec: float = AX_GAP_SEC,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    telephone_filter: bool = False,
    eq_gains_db: Mapping[int | float, float] | None = None,
    eq_q: float = 1.414,
    preamp_mode: PreampMode = "fixed_headroom",
    headroom_dbfs: float = HEADROOM_DBFS,
    snr_db: float | None = None,
    ear: EarChannel = "binaural",
    fade_ms: float = FADE_MS,
    soft_limiter_ceiling: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Process two speech tokens separated by a silent gap into stereo (N, 2)."""
    shaped_a = apply_fade(
        _shape_speech(
            speech_a,
            sample_rate_hz=sample_rate_hz,
            telephone_filter=telephone_filter,
            eq_gains_db=eq_gains_db,
            eq_q=eq_q,
            preamp_mode=preamp_mode,
            headroom_dbfs=headroom_dbfs,
        ),
        fade_ms=fade_ms,
        sample_rate_hz=sample_rate_hz,
    )
    shaped_b = apply_fade(
        _shape_speech(
            speech_b,
            sample_rate_hz=sample_rate_hz,
            telephone_filter=telephone_filter,
            eq_gains_db=eq_gains_db,
            eq_q=eq_q,
            preamp_mode=preamp_mode,
            headroom_dbfs=headroom_dbfs,
        ),
        fade_ms=fade_ms,
        sample_rate_hz=sample_rate_hz,
    )
    gap_samples = max(0, int(round(gap_sec * sample_rate_hz)))
    combined = np.concatenate(
        [shaped_a, np.zeros(gap_samples, dtype=np.float64), shaped_b]
    )

    if snr_db is not None and combined.size > 0:
        speech_ref = np.concatenate([shaped_a, shaped_b])
        noise = generate_pink_noise(combined.shape[0], sample_rate_hz=sample_rate_hz, rng=rng)
        combined = combined + scale_noise_to_snr(speech_ref, noise, snr_db)
        combined = apply_fade(combined, fade_ms=fade_ms, sample_rate_hz=sample_rate_hz)

    combined = soft_limit(combined, ceiling=soft_limiter_ceiling)
    return pan_mono_to_stereo(combined, ear=ear)
