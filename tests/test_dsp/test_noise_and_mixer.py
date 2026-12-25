"""Tests for pink noise generation, exact SNR scaling, and full DSP mixer pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speechclarity.config import AX_GAP_SEC, SAMPLE_RATE_HZ
from speechclarity.dsp.mixer import (
    PreampMode,
    build_ax_stimulus_pair,
    load_wav_mono,
    process_speech,
)
from speechclarity.dsp.noise import compute_rms, generate_pink_noise, scale_noise_to_snr


def _synthetic_speech(duration_sec: float = 0.6, amplitude: float = 0.7) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE_HZ * duration_sec), dtype=np.float64) / SAMPLE_RATE_HZ
    raw = (
        0.5 * np.sin(2.0 * np.pi * 250.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 4000.0 * t)
    )
    return (raw / np.max(np.abs(raw))) * amplitude


def test_pink_noise_has_negative_3db_per_octave_slope() -> None:
    pink = generate_pink_noise(SAMPLE_RATE_HZ * 4, sample_rate_hz=SAMPLE_RATE_HZ, seed=42)
    assert compute_rms(pink) == pytest.approx(1.0, abs=1e-6)

    spectrum = np.abs(np.fft.rfft(pink)) ** 2
    freqs = np.fft.rfftfreq(pink.size, d=1.0 / SAMPLE_RATE_HZ)

    def band_power_db(low: float, high: float) -> float:
        mask = (freqs >= low) & (freqs < high)
        return float(10.0 * np.log10(np.mean(spectrum[mask])))

    # Pink noise power density drops ~3 dB per octave (6 dB across 2 octaves)
    p_500 = band_power_db(450.0, 550.0)
    p_2000 = band_power_db(1800.0, 2200.0)
    p_8000 = band_power_db(7200.0, 8800.0)
    assert (p_500 - p_2000) == pytest.approx(6.0, abs=1.0)
    assert (p_2000 - p_8000) == pytest.approx(6.0, abs=1.0)


@pytest.mark.parametrize("target_snr_db", [-10.0, -3.0, 0.0, 6.0, 12.0])
def test_scale_noise_to_snr_is_exact(target_snr_db: float) -> None:
    speech = _synthetic_speech(duration_sec=0.5)
    noise = generate_pink_noise(speech.size, seed=7)
    scaled = scale_noise_to_snr(speech, noise, target_snr_db)
    measured_snr_db = 20.0 * np.log10(compute_rms(speech) / compute_rms(scaled))
    assert measured_snr_db == pytest.approx(target_snr_db, abs=1e-6)


@pytest.mark.parametrize("preamp_mode", ["fixed_headroom", "auto_preamp"])
@pytest.mark.parametrize("telephone_filter", [False, True])
@pytest.mark.parametrize("snr_db", [None, -6.0, 6.0])
@pytest.mark.parametrize("ear", ["left", "right", "binaural"])
def test_process_speech_clipping_protection_clicks_and_channel_isolation(
    preamp_mode: PreampMode,
    telephone_filter: bool,
    snr_db: float | None,
    ear: str,
) -> None:
    speech = _synthetic_speech(duration_sec=0.4, amplitude=0.95)
    eq_gains = {500: 6.0, 2000: 12.0, 4000: 18.0, 6000: 18.0}

    stereo = process_speech(
        speech,
        telephone_filter=telephone_filter,
        eq_gains_db=eq_gains,
        preamp_mode=preamp_mode,
        snr_db=snr_db,
        ear=ear,  # type: ignore[arg-type]
        rng=np.random.default_rng(123),
    )

    assert stereo.dtype == np.float32
    assert stereo.shape == (speech.size, 2)
    assert float(np.max(np.abs(stereo))) <= 1.0

    # Fade-in / fade-out prevents clicks at buffer boundaries
    assert np.allclose(stereo[0], 0.0, atol=1e-7)
    assert np.allclose(stereo[-1], 0.0, atol=1e-7)
    assert float(np.max(np.abs(stereo[:10]))) < 0.02
    assert float(np.max(np.abs(stereo[-10:]))) < 0.02
    assert float(np.max(np.abs(np.diff(stereo[:10], axis=0)))) < 0.01
    assert float(np.max(np.abs(np.diff(stereo[-10:], axis=0)))) < 0.01

    if ear == "left":
        assert np.all(stereo[:, 1] == 0.0)
        assert float(np.max(np.abs(stereo[:, 0]))) > 0.05
    elif ear == "right":
        assert np.all(stereo[:, 0] == 0.0)
        assert float(np.max(np.abs(stereo[:, 1]))) > 0.05
    else:
        assert np.array_equal(stereo[:, 0], stereo[:, 1])
        assert float(np.max(np.abs(stereo[:, 0]))) > 0.05


def test_build_ax_stimulus_pair_inserts_gap_and_respects_channel_isolation() -> None:
    token_a = _synthetic_speech(duration_sec=0.25, amplitude=0.8)
    token_b = _synthetic_speech(duration_sec=0.30, amplitude=0.8)
    pair = build_ax_stimulus_pair(
        token_a,
        token_b,
        gap_sec=AX_GAP_SEC,
        eq_gains_db={4000: 18.0},
        ear="right",
    )

    expected_gap = int(round(AX_GAP_SEC * SAMPLE_RATE_HZ))
    assert pair.shape == (token_a.size + expected_gap + token_b.size, 2)
    assert float(np.max(np.abs(pair))) <= 1.0
    assert np.all(pair[:, 0] == 0.0)

    gap_slice = pair[token_a.size : token_a.size + expected_gap, 1]
    assert np.all(gap_slice == 0.0)


def test_load_wav_mono_reads_pcm16_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    tone = _synthetic_speech(duration_sec=0.2, amplitude=0.5)
    sf.write(wav_path, tone, SAMPLE_RATE_HZ, subtype="PCM_16")

    loaded = load_wav_mono(wav_path)
    assert loaded.ndim == 1
    assert loaded.dtype == np.float64
    assert loaded.size == tone.size
    assert np.allclose(loaded, tone, atol=1e-4)
