"""Pure DSP filters, fade windows, and soft limiter (no Qt or audio I/O)."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy import signal

from speechclarity.config import (
    FADE_MS,
    SAMPLE_RATE_HZ,
    TELEPHONE_HIGHCUT_HZ,
    TELEPHONE_LOWCUT_HZ,
)


def bandpass_filter(
    samples: np.ndarray,
    lowcut_hz: float = TELEPHONE_LOWCUT_HZ,
    highcut_hz: float = TELEPHONE_HIGHCUT_HZ,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter (default 300-3400 Hz telephone channel)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    nyquist = sample_rate_hz / 2.0
    if not (0.0 < lowcut_hz < highcut_hz < nyquist):
        raise ValueError(
            f"Invalid bandpass cutoffs ({lowcut_hz}, {highcut_hz}) for fs={sample_rate_hz}"
        )
    if order < 1:
        raise ValueError(f"Filter order must be >= 1, got {order}")
    sos = signal.butter(
        order,
        [lowcut_hz, highcut_hz],
        btype="bandpass",
        fs=sample_rate_hz,
        output="sos",
    )
    return np.asarray(signal.sosfilt(sos, x), dtype=np.float64)


def peaking_eq(
    samples: np.ndarray,
    center_hz: float,
    gain_db: float,
    q: float = 1.414,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Apply a single RBJ biquad parametric peaking EQ filter."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0 or abs(gain_db) < 1e-6:
        return x.copy()
    nyquist = sample_rate_hz / 2.0
    if not (0.0 < center_hz < nyquist):
        raise ValueError(f"Center frequency {center_hz} Hz out of range (0, {nyquist})")
    if q <= 0.0:
        raise ValueError(f"Q factor must be positive, got {q}")

    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * center_hz / sample_rate_hz
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp

    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return np.asarray(signal.lfilter(b, a, x), dtype=np.float64)


def apply_eq_bands(
    samples: np.ndarray,
    band_gains_db: Mapping[int | float, float],
    q: float = 1.414,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Cascade peaking EQ filters for a mapping of {center_hz: gain_db}."""
    out = np.asarray(samples, dtype=np.float64).copy()
    for freq_hz, gain_db in band_gains_db.items():
        if abs(float(gain_db)) >= 1e-6:
            out = peaking_eq(
                out,
                center_hz=float(freq_hz),
                gain_db=float(gain_db),
                q=q,
                sample_rate_hz=sample_rate_hz,
            )
    return out


def apply_fade(
    samples: np.ndarray,
    fade_ms: float = FADE_MS,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Apply smooth raised-cosine fade-in and fade-out to prevent audio clicks."""
    out = np.asarray(samples, dtype=np.float64).copy()
    if out.size == 0 or fade_ms <= 0.0:
        return out

    n_samples = out.shape[0]
    fade_samples = min(int(round(fade_ms * sample_rate_hz / 1000.0)), n_samples // 2)
    if fade_samples <= 0:
        return out

    t = np.linspace(0.0, math.pi, fade_samples, endpoint=True)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = fade_in[::-1]

    if out.ndim == 2:
        out[:fade_samples, :] *= fade_in[:, None]
        out[-fade_samples:, :] *= fade_out[:, None]
    else:
        out[:fade_samples] *= fade_in
        out[-fade_samples:] *= fade_out
    return out


def soft_limit(
    samples: np.ndarray,
    ceiling: float = 1.0,
    knee_threshold: float = 0.85,
) -> np.ndarray:
    """Soft-knee saturation limiter guaranteeing max(abs(output)) <= ceiling."""
    if not (0.0 < knee_threshold < ceiling <= 1.0):
        raise ValueError(
            f"Expected 0 < knee_threshold ({knee_threshold}) < ceiling ({ceiling}) <= 1.0"
        )
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return x.copy()

    abs_x = np.abs(x)
    headroom = ceiling - knee_threshold
    excess = np.maximum(abs_x - knee_threshold, 0.0) / headroom
    compressed = knee_threshold + headroom * np.tanh(excess)
    out = np.where(abs_x <= knee_threshold, x, np.sign(x) * compressed)
    return np.clip(out, -ceiling, ceiling)
