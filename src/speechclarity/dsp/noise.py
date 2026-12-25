"""Mathematical pink noise generation and exact SNR scaling."""

from __future__ import annotations

import numpy as np

from speechclarity.config import SAMPLE_RATE_HZ


def compute_rms(samples: np.ndarray) -> float:
    """Return root-mean-square amplitude of a signal (0.0 for empty arrays)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def generate_pink_noise(
    num_samples: int,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate unit-RMS pink noise (-3 dB/octave power slope) via FFT shaping."""
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    if num_samples == 0:
        return np.zeros(0, dtype=np.float64)
    if num_samples == 1:
        return np.zeros(1, dtype=np.float64)

    generator = rng if rng is not None else np.random.default_rng(seed)
    white = generator.standard_normal(num_samples)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate_hz)
    spectrum = np.fft.rfft(white)

    spectrum[0] = 0.0
    if freqs.size > 1:
        spectrum[1:] /= np.sqrt(freqs[1:])

    pink = np.fft.irfft(spectrum, n=num_samples)
    rms = compute_rms(pink)
    if rms > 0.0:
        pink /= rms
    return np.asarray(pink, dtype=np.float64)


def scale_noise_to_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    """Scale noise so 20*log10(rms(speech) / rms(scaled_noise)) == snr_db."""
    speech_rms = compute_rms(speech)
    noise_rms = compute_rms(noise)
    if speech_rms == 0.0 or noise_rms == 0.0:
        return np.zeros_like(noise, dtype=np.float64)
    target_noise_rms = speech_rms * (10.0 ** (-snr_db / 20.0))
    return np.asarray(noise, dtype=np.float64) * (target_noise_rms / noise_rms)
