"""Unit tests for SpeechLevelMeter gating, modulation, accuracy, and click rejection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from speechclarity.audio.level_ring import BlockFeatures
from speechclarity.config import DATASET_DIR, SAMPLE_RATE_HZ
from speechclarity.core.speech_level_meter import SpeechLevelMeter
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.enhancer import EnhancerProcessor
from speechclarity.dsp.noise import generate_pink_noise

_BLOCK = 512


def _meter_waveform(
    samples: np.ndarray,
    *,
    settings: SoundEnhancerSettings | None = None,
    sr: int = SAMPLE_RATE_HZ,
) -> tuple[SpeechLevelMeter, np.ndarray]:
    cfg = settings if settings is not None else SoundEnhancerSettings(enabled=True)
    proc = EnhancerProcessor(settings=cfg, sample_rate_hz=sr)
    proc.set_metering_enabled(True)
    ring = proc.feature_ring
    meter = SpeechLevelMeter()
    cursor = ring.write_index
    outputs: list[np.ndarray] = []

    for start in range(0, samples.shape[0], _BLOCK):
        chunk = samples[start : start + _BLOCK]
        outputs.append(proc.process(chunk))
        batch, cursor, _ = ring.read_since(cursor)
        if len(batch) > 0:
            meter.push(batch)
    return meter, np.concatenate(outputs, axis=0)


def test_non_speech_signals_yield_zero_active_sec() -> None:
    dur = 6.0
    t = np.arange(int(dur * SAMPLE_RATE_HZ), dtype=np.float64) / SAMPLE_RATE_HZ
    silence = np.zeros_like(t)
    pink = generate_pink_noise(t.size, sample_rate_hz=SAMPLE_RATE_HZ, rng=np.random.default_rng(7))
    pink *= 0.08

    # Ringback 425 Hz: 0.8 s on / 3.2 s off.
    cycle = t % 4.0
    ring_425 = np.where(cycle < 0.8, 0.2 * np.sin(2.0 * math.pi * 425.0 * t), 0.0)
    # Dual-tone US ringback 440 + 480 Hz.
    ring_dual = np.where(
        cycle < 2.0,
        0.12 * (np.sin(2.0 * math.pi * 440.0 * t) + np.sin(2.0 * math.pi * 480.0 * t)),
        0.0,
    )
    hum_50 = 0.2 * np.sin(2.0 * math.pi * 50.0 * t)

    for sig in (silence, pink, ring_425, ring_dual, hum_50):
        meter, _ = _meter_waveform(sig)
        snap = meter.snapshot()
        assert snap.active_sec == 0.0
        assert snap.active_level_db is None
        assert snap.confidence == 0.0


def test_am_4hz_speech_like_wave_accuracy_within_1db() -> None:
    dur = 5.0
    t = np.arange(int(dur * SAMPLE_RATE_HZ), dtype=np.float64) / SAMPLE_RATE_HZ
    env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.0 * t)
    wave = 0.2 * env * np.sin(2.0 * math.pi * 1500.0 * t)

    meter, post_out = _meter_waveform(wave)
    snap = meter.snapshot()
    true_active_db = 10.0 * math.log10(float(np.mean(np.square(post_out))))
    assert snap.active_sec >= 4.0
    assert snap.active_level_db is not None
    assert abs(snap.active_level_db - true_active_db) <= 1.0
    assert snap.confidence >= 0.9


@pytest.mark.skipif(not (DATASET_DIR / "manifest.json").exists(), reason="dataset missing")
@pytest.mark.parametrize("dynamic_boost", [0.0, 10.0])
def test_dataset_wav_accuracy_with_and_without_wdrc(dynamic_boost: float) -> None:
    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    previews = repo.manifest.by_type("preview")[:4]
    mono = np.concatenate([repo.load_audio(s.id) * 0.5 for s in previews])
    cfg = SoundEnhancerSettings(enabled=True, dynamic_boost=dynamic_boost, volume_db=0.0)
    meter, post_out = _meter_waveform(mono, settings=cfg, sr=repo.sample_rate_hz)

    snap = meter.snapshot()
    true_db = 10.0 * math.log10(max(float(np.mean(np.square(post_out))), 1e-12))
    assert snap.active_sec >= 1.5
    assert snap.active_level_db is not None
    assert abs(snap.active_level_db - true_db) <= 1.0


def test_trimmed_mean_rejects_short_click_spikes() -> None:
    meter = SpeechLevelMeter()
    dt = 0.02
    n = 200  # 4.0 s total
    # Speech-like energy alternating -30 dB and -18 dB (mean active ~ -20.5 dB).
    energies = np.array(
        [10.0 ** ((-18.0 if (i // 5) % 2 == 0 else -30.0) / 10.0) for i in range(n)],
        dtype=np.float32,
    )
    band = energies * 0.6
    peaks = np.sqrt(energies * 2.0).astype(np.float32)
    clean_batch = BlockFeatures(
        pre_energy=energies,
        speech_band_energy=band,
        post_energy=energies,
        post_peak=peaks,
        dt_sec=np.full(n, dt, dtype=np.float32),
    )
    meter.push(clean_batch)
    clean_level = meter.snapshot().active_level_db
    assert clean_level is not None

    # Inject 3 full-scale click spikes (1.5% of frames, well inside top 5% trim).
    spiky_post = energies.copy()
    spiky_peak = peaks.copy()
    spiky_post[[20, 90, 150]] = 1.0
    spiky_peak[[20, 90, 150]] = 1.0
    meter_spiky = SpeechLevelMeter()
    meter_spiky.push(
        BlockFeatures(
            pre_energy=energies,
            speech_band_energy=band,
            post_energy=spiky_post,
            post_peak=spiky_peak,
            dt_sec=np.full(n, dt, dtype=np.float32),
        )
    )
    spiky_level = meter_spiky.snapshot().active_level_db
    assert spiky_level is not None
    assert abs(spiky_level - clean_level) < 0.5


def test_continuous_speech_does_not_pollute_noise_floor() -> None:
    meter = SpeechLevelMeter()
    dt = 0.05
    # 3 s of quiet line pauses at -68 dB.
    n_quiet = 60
    q_e = 10.0 ** (-68.0 / 10.0)
    quiet = BlockFeatures(
        pre_energy=np.full(n_quiet, q_e, dtype=np.float32),
        speech_band_energy=np.full(n_quiet, q_e * 0.5, dtype=np.float32),
        post_energy=np.full(n_quiet, q_e, dtype=np.float32),
        post_peak=np.full(n_quiet, math.sqrt(q_e * 2.0), dtype=np.float32),
        dt_sec=np.full(n_quiet, dt, dtype=np.float32),
    )
    meter.push(quiet)
    # 5 s of continuous speech at -20 dB without pauses.
    n_sp = 100
    s_e = 10.0 ** (-20.0 / 10.0)
    speech = BlockFeatures(
        pre_energy=np.full(n_sp, s_e, dtype=np.float32),
        speech_band_energy=np.full(n_sp, s_e * 0.65, dtype=np.float32),
        post_energy=np.full(n_sp, s_e, dtype=np.float32),
        post_peak=np.full(n_sp, math.sqrt(s_e * 2.0), dtype=np.float32),
        dt_sec=np.full(n_sp, dt, dtype=np.float32),
    )
    snap = meter.push(speech)
    assert snap.post_noise_db <= -60.0


@pytest.mark.parametrize("carrier_hz", [350.0, 600.0])
def test_low_frequency_male_speech_detected_by_widened_band(carrier_hz: float) -> None:
    dur = 5.0
    t = np.arange(int(dur * SAMPLE_RATE_HZ), dtype=np.float64) / SAMPLE_RATE_HZ
    env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.0 * t)
    wave = 0.2 * env * np.sin(2.0 * math.pi * carrier_hz * t)

    meter, _ = _meter_waveform(wave)
    snap = meter.snapshot()
    assert snap.active_sec >= 3.5
    assert snap.active_level_db is not None


def test_mid_speech_start_does_not_pollute_noise_floor() -> None:
    meter = SpeechLevelMeter()
    dt = 0.02
    n = 150  # 3.0 s total, starting directly with modulated loud speech.
    energies = np.array(
        [10.0 ** ((-18.0 if (i // 5) % 2 == 0 else -30.0) / 10.0) for i in range(n)],
        dtype=np.float32,
    )
    batch = BlockFeatures(
        pre_energy=energies,
        speech_band_energy=energies * 0.6,
        post_energy=energies,
        post_peak=np.sqrt(energies * 2.0).astype(np.float32),
        dt_sec=np.full(n, dt, dtype=np.float32),
    )
    snap = meter.push(batch)
    assert snap.active_sec >= 1.5
    assert snap.post_noise_db <= -60.0


def test_steady_background_noise_calibrates_noise_floor() -> None:
    meter = SpeechLevelMeter()
    dt = 0.02
    n_noise = 120  # 2.4 s of steady -48 dBFS background noise (std == 0 < 3.5 dB).
    noise_e = 10.0 ** (-48.0 / 10.0)
    noise_batch = BlockFeatures(
        pre_energy=np.full(n_noise, noise_e, dtype=np.float32),
        speech_band_energy=np.full(n_noise, noise_e * 0.5, dtype=np.float32),
        post_energy=np.full(n_noise, noise_e, dtype=np.float32),
        post_peak=np.full(n_noise, math.sqrt(noise_e * 2.0), dtype=np.float32),
        dt_sec=np.full(n_noise, dt, dtype=np.float32),
    )
    snap = meter.push(noise_batch)
    assert snap.active_sec == 0.0
    assert -51.0 <= snap.post_noise_db <= -45.0

    # Steady loud tone/vowel (> -35 dBFS) must not pollute the noise floor.
    loud_meter = SpeechLevelMeter()
    n_loud = 80  # 1.6 s
    loud_e = 10.0 ** (-20.0 / 10.0)
    loud_batch = BlockFeatures(
        pre_energy=np.full(n_loud, loud_e, dtype=np.float32),
        speech_band_energy=np.full(n_loud, loud_e * 0.5, dtype=np.float32),
        post_energy=np.full(n_loud, loud_e, dtype=np.float32),
        post_peak=np.full(n_loud, math.sqrt(loud_e * 2.0), dtype=np.float32),
        dt_sec=np.full(n_loud, dt, dtype=np.float32),
    )
    loud_snap = loud_meter.push(loud_batch)
    assert loud_snap.post_noise_db <= -60.0
