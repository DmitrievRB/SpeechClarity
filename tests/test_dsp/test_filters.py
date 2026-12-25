"""FFT frequency-response, fade, and soft-limiter tests for speechclarity.dsp.filters."""

from __future__ import annotations

import numpy as np
import pytest

from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.dsp.filters import (
    apply_eq_bands,
    apply_fade,
    bandpass_filter,
    peaking_eq,
    soft_limit,
)


def _tone_gain_db(freq_hz: float, duration_sec: float = 1.0) -> tuple[np.ndarray, float]:
    t = np.arange(int(SAMPLE_RATE_HZ * duration_sec), dtype=np.float64) / SAMPLE_RATE_HZ
    tone = np.sin(2.0 * np.pi * freq_hz * t)
    return tone, float(freq_hz)


def _fft_magnitude_at_hz(samples: np.ndarray, target_hz: float) -> float:
    window = np.hanning(samples.size)
    spectrum = np.fft.rfft(samples * window)
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / SAMPLE_RATE_HZ)
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    return float(20.0 * np.log10(np.abs(spectrum[idx]) + 1e-12))


@pytest.mark.parametrize(
    ("freq_hz", "min_gain_db", "max_gain_db"),
    [
        (80.0, -90.0, -35.0),
        (150.0, -60.0, -18.0),
        (300.0, -4.5, -1.5),
        (1000.0, -0.5, 0.5),
        (2000.0, -0.5, 0.5),
        (3400.0, -4.5, -1.5),
        (8000.0, -60.0, -25.0),
        (12000.0, -80.0, -35.0),
    ],
)
def test_bandpass_filter_fft_response(
    freq_hz: float,
    min_gain_db: float,
    max_gain_db: float,
) -> None:
    tone, _ = _tone_gain_db(freq_hz)
    filtered = bandpass_filter(tone, lowcut_hz=300.0, highcut_hz=3400.0)
    gain_db = _fft_magnitude_at_hz(filtered, freq_hz) - _fft_magnitude_at_hz(tone, freq_hz)
    assert min_gain_db <= gain_db <= max_gain_db


@pytest.mark.parametrize("center_hz", [500, 1000, 2000, 3000, 4000, 6000])
@pytest.mark.parametrize("gain_db", [18.0, 6.0, -6.0, 0.0])
def test_peaking_eq_fft_gain_at_center(center_hz: int, gain_db: float) -> None:
    tone, _ = _tone_gain_db(float(center_hz), duration_sec=0.5)
    processed = peaking_eq(tone, center_hz=center_hz, gain_db=gain_db, q=1.414)
    measured_gain_db = (
        _fft_magnitude_at_hz(processed, center_hz) - _fft_magnitude_at_hz(tone, center_hz)
    )
    assert measured_gain_db == pytest.approx(gain_db, abs=0.5)


def test_apply_eq_bands_boosts_multiple_bands() -> None:
    t = np.arange(SAMPLE_RATE_HZ, dtype=np.float64) / SAMPLE_RATE_HZ
    signal = 0.5 * np.sin(2.0 * np.pi * 500.0 * t) + 0.5 * np.sin(2.0 * np.pi * 4000.0 * t)
    processed = apply_eq_bands(signal, {500: -6.0, 4000: 12.0})
    gain_500 = _fft_magnitude_at_hz(processed, 500.0) - _fft_magnitude_at_hz(signal, 500.0)
    gain_4000 = _fft_magnitude_at_hz(processed, 4000.0) - _fft_magnitude_at_hz(signal, 4000.0)
    assert gain_500 == pytest.approx(-6.0, abs=0.7)
    assert gain_4000 == pytest.approx(12.0, abs=0.7)


@pytest.mark.parametrize("ndim", [1, 2])
def test_apply_fade_eliminates_edge_discontinuities(ndim: int) -> None:
    mono = np.ones(SAMPLE_RATE_HZ // 10, dtype=np.float64)
    signal = mono if ndim == 1 else np.column_stack([mono, -mono])
    faded = apply_fade(signal, fade_ms=15.0, sample_rate_hz=SAMPLE_RATE_HZ)

    assert np.allclose(faded[0], 0.0, atol=1e-12)
    assert np.allclose(faded[-1], 0.0, atol=1e-12)
    max_step = float(np.max(np.abs(np.diff(faded, axis=0))))
    assert max_step < 0.01


@pytest.mark.parametrize("peak_in", [0.5, 0.85, 1.0, 2.5, 10.0, 50.0])
def test_soft_limit_enforces_ceiling(peak_in: float) -> None:
    t = np.arange(4800, dtype=np.float64) / SAMPLE_RATE_HZ
    signal = peak_in * np.sin(2.0 * np.pi * 1000.0 * t)
    limited = soft_limit(signal, ceiling=1.0, knee_threshold=0.85)
    assert float(np.max(np.abs(limited))) <= 1.0
    if peak_in <= 0.85:
        assert np.allclose(limited, signal, atol=1e-12)


def test_filter_validation_errors() -> None:
    x = np.zeros(100, dtype=np.float64)
    with pytest.raises(ValueError):
        bandpass_filter(x, lowcut_hz=4000.0, highcut_hz=3400.0)
    with pytest.raises(ValueError):
        peaking_eq(x, center_hz=30000.0, gain_db=6.0)
    with pytest.raises(ValueError):
        peaking_eq(x, center_hz=1000.0, gain_db=6.0, q=0.0)
    with pytest.raises(ValueError):
        soft_limit(x, ceiling=1.2, knee_threshold=0.85)
