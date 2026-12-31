"""Unit tests for the stateful streaming and batch EnhancerProcessor."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp import EnhancerProcessor, apply_enhancer, compute_rms


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(round(duration_sec * SAMPLE_RATE_HZ)), dtype=np.float64) / SAMPLE_RATE_HZ
    return amp * np.sin(2.0 * math.pi * freq_hz * t)


def _db(ratio: float) -> float:
    return 20.0 * math.log10(max(ratio, 1e-12))


def test_disabled_enhancer_bypasses_signal_and_clips_safely() -> None:
    tone = _sine(1000.0, 0.2, amp=0.3).astype(np.float32)
    stereo = np.column_stack((tone, -tone))
    settings = SoundEnhancerSettings(
        enabled=False,
        eq_left_db={4000: 12.0},
        clarity=10.0,
        dynamic_boost=10.0,
        volume_db=12.0,
    )
    out = apply_enhancer(stereo, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    assert out.shape == stereo.shape
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, stereo, atol=1e-6)

    hot = np.full((128, 2), 1.5, dtype=np.float32)
    clipped = apply_enhancer(hot, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    assert float(np.max(np.abs(clipped))) <= 1.0


def test_separate_lr_eq_processes_each_ear_independently() -> None:
    tone = _sine(4000.0, 0.3, amp=0.15)
    stereo = np.column_stack((tone, tone))
    settings = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={4000: 8.0},
        eq_right_db={4000: -8.0},
    )
    out = apply_enhancer(stereo, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    skip = SAMPLE_RATE_HZ // 20
    in_rms = compute_rms(tone[skip:])
    left_gain_db = _db(compute_rms(out[skip:, 0]) / in_rms)
    right_gain_db = _db(compute_rms(out[skip:, 1]) / in_rms)
    assert left_gain_db == pytest.approx(8.0, abs=0.5)
    assert right_gain_db == pytest.approx(-8.0, abs=0.5)


def test_clarity_boosts_consonant_band_relative_to_low_mid() -> None:
    low_tone = _sine(500.0, 0.3, amp=0.15)
    high_tone = _sine(4000.0, 0.3, amp=0.15)
    settings = SoundEnhancerSettings(enabled=True, clarity=10.0)
    out_low = apply_enhancer(low_tone, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    out_high = apply_enhancer(high_tone, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    skip = SAMPLE_RATE_HZ // 20
    low_gain_db = _db(compute_rms(out_low[skip:]) / compute_rms(low_tone[skip:]))
    high_gain_db = _db(compute_rms(out_high[skip:]) / compute_rms(high_tone[skip:]))
    assert abs(low_gain_db) < 1.0
    assert high_gain_db > 6.0
    assert high_gain_db - low_gain_db > 5.5


def test_dynamic_boost_brings_quiet_segment_closer_to_loud_segment() -> None:
    quiet = _sine(1000.0, 0.25, amp=0.025)
    loud = _sine(1000.0, 0.25, amp=0.5)
    signal_mono = np.concatenate([quiet, loud])
    n = quiet.shape[0]
    skip = SAMPLE_RATE_HZ // 10

    raw_gap_db = _db(compute_rms(loud[skip:]) / compute_rms(quiet[skip:]))
    settings = SoundEnhancerSettings(enabled=True, dynamic_boost=8.0)
    processed = apply_enhancer(signal_mono, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    new_gap_db = _db(compute_rms(processed[n + skip :]) / compute_rms(processed[skip:n]))
    assert new_gap_db < raw_gap_db - 6.0
    assert compute_rms(processed[skip:n]) > compute_rms(quiet[skip:]) * 1.5
    assert float(np.max(np.abs(processed))) <= 1.0


def test_volume_db_and_extreme_settings_respect_ceiling() -> None:
    tone = _sine(1000.0, 0.2, amp=0.1)
    boosted = apply_enhancer(
        tone, SoundEnhancerSettings(enabled=True, volume_db=6.0), sample_rate_hz=SAMPLE_RATE_HZ
    )
    skip = SAMPLE_RATE_HZ // 20
    assert _db(compute_rms(boosted[skip:]) / compute_rms(tone[skip:])) == pytest.approx(
        6.0, abs=0.2
    )

    extreme = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={b: 12.0 for b in (500, 1000, 2000, 3000, 4000, 6000, 8000)},
        eq_right_db={b: 12.0 for b in (500, 1000, 2000, 3000, 4000, 6000, 8000)},
        clarity=10.0,
        dynamic_boost=10.0,
        volume_db=12.0,
    )
    loud_stereo = np.column_stack((_sine(4000.0, 0.2, amp=0.9), _sine(3000.0, 0.2, amp=0.9)))
    out = apply_enhancer(loud_stereo, extreme, sample_rate_hz=SAMPLE_RATE_HZ)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0


def test_stateful_chunk_processing_matches_batch_without_clicks() -> None:
    rng = np.random.default_rng(42)
    stereo = np.column_stack(
        (
            _sine(1200.0, 0.15, amp=0.25) + 0.05 * rng.standard_normal(int(0.15 * SAMPLE_RATE_HZ)),
            _sine(3800.0, 0.15, amp=0.18) + 0.05 * rng.standard_normal(int(0.15 * SAMPLE_RATE_HZ)),
        )
    )
    settings = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={500: -2.0, 4000: 6.0},
        eq_right_db={1000: 3.0, 6000: 5.0},
        clarity=6.0,
        dynamic_boost=5.0,
        volume_db=2.0,
    )
    batch_out = apply_enhancer(stereo, settings, sample_rate_hz=SAMPLE_RATE_HZ)

    processor = EnhancerProcessor(settings=settings, sample_rate_hz=SAMPLE_RATE_HZ)
    chunk_sizes = [13, 128, 7, 512, 33, 1024, 1, 255]
    parts: list[np.ndarray] = []
    pos = 0
    idx = 0
    while pos < stereo.shape[0]:
        size = chunk_sizes[idx % len(chunk_sizes)]
        parts.append(processor.process(stereo[pos : pos + size]))
        pos += size
        idx += 1
    stream_out = np.vstack(parts)
    np.testing.assert_allclose(stream_out, batch_out, atol=1e-6)


def test_hot_update_settings_and_edge_cases() -> None:
    processor = EnhancerProcessor(
        settings=SoundEnhancerSettings(enabled=True, eq_left_db={4000: 0.0}),
        sample_rate_hz=SAMPLE_RATE_HZ,
    )
    chunk = np.column_stack((_sine(4000.0, 0.1, amp=0.15), _sine(4000.0, 0.1, amp=0.15)))
    first = processor.process(chunk)

    processor.update_settings(
        SoundEnhancerSettings(enabled=True, eq_left_db={4000: 9.0}, eq_right_db={4000: -6.0})
    )
    second = processor.process(chunk)
    skip = SAMPLE_RATE_HZ // 40
    assert compute_rms(second[skip:, 0]) > compute_rms(first[skip:, 0]) * 2.0
    assert compute_rms(second[skip:, 1]) < compute_rms(first[skip:, 1]) * 0.65
    assert np.all(np.isfinite(second))

    assert processor.process(np.zeros((0, 2), dtype=np.float32)).shape == (0, 2)
    assert processor.process(np.zeros((0,), dtype=np.float32)).shape == (0,)
    with pytest.raises(ValueError):
        processor.process(np.zeros((16, 3), dtype=np.float32))


def test_two_band_wdrc_keeps_high_consonant_boosted_during_loud_vowel() -> None:
    from scipy import signal as sp_signal

    dur = 0.4
    loud_vowel = _sine(500.0, dur, amp=0.5)
    quiet_consonant = _sine(4000.0, dur, amp=0.025)
    mixed = loud_vowel + quiet_consonant
    skip = SAMPLE_RATE_HZ // 10

    settings = SoundEnhancerSettings(enabled=True, dynamic_boost=8.0)
    processed = apply_enhancer(mixed, settings, sample_rate_hz=SAMPLE_RATE_HZ)

    hp = sp_signal.butter(4, 2500.0, btype="highpass", fs=SAMPLE_RATE_HZ, output="sos")
    in_hf = sp_signal.sosfilt(hp, mixed)
    out_hf = sp_signal.sosfilt(hp, processed)
    hf_gain_db = _db(compute_rms(out_hf[skip:]) / compute_rms(in_hf[skip:]))
    assert hf_gain_db > 4.0


def test_wdrc_noise_floor_does_not_boost_near_silence() -> None:
    near_silence = _sine(1000.0, 0.3, amp=10.0 ** (-70.0 / 20.0))
    settings = SoundEnhancerSettings(enabled=True, dynamic_boost=10.0)
    processed = apply_enhancer(near_silence, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    skip = SAMPLE_RATE_HZ // 10
    gain_db = _db(compute_rms(processed[skip:]) / compute_rms(near_silence[skip:]))
    assert gain_db < 1.5


def test_auto_headroom_prevents_combined_eq_clarity_overload() -> None:
    settings = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={b: 12.0 for b in (500, 1000, 2000, 3000, 4000, 6000, 8000)},
        eq_right_db={b: 12.0 for b in (500, 1000, 2000, 3000, 4000, 6000, 8000)},
        clarity=10.0,
    )
    processor = EnhancerProcessor(settings=settings, sample_rate_hz=SAMPLE_RATE_HZ)
    assert processor.headroom_gain_db < -3.0

    tone = np.column_stack((_sine(4000.0, 0.2, amp=0.25), _sine(4000.0, 0.2, amp=0.25)))
    out = processor.process(tone)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0


def test_call_trim_zero_matches_default_and_skips_filter_recompile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SoundEnhancerSettings(
        enabled=True, eq_left_db={2000: 4.0}, clarity=5.0, dynamic_boost=4.0, volume_db=-2.0
    )
    tone = np.column_stack((_sine(1500.0, 0.1, amp=0.15), _sine(1500.0, 0.1, amp=0.15)))
    proc_ref = EnhancerProcessor(settings=settings, sample_rate_hz=SAMPLE_RATE_HZ)
    proc_trim = EnhancerProcessor(settings=settings, sample_rate_hz=SAMPLE_RATE_HZ)

    def _fail_compile(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("_compile_filters must not be called by set_call_trim_db")

    monkeypatch.setattr(proc_trim, "_compile_filters", _fail_compile)
    proc_trim.set_call_trim_db(0.0)
    assert proc_trim.call_trim_db == pytest.approx(0.0)
    np.testing.assert_allclose(proc_trim.process(tone), proc_ref.process(tone), atol=1e-7)

    proc_trim.set_call_trim_db(6.0)
    assert proc_trim.call_trim_db == pytest.approx(6.0)


def test_call_trim_30ms_ramp_and_total_volume_clamp() -> None:
    settings = SoundEnhancerSettings(enabled=True, volume_db=8.0)
    proc = EnhancerProcessor(settings=settings, sample_rate_hz=SAMPLE_RATE_HZ)
    block = 512
    tone = np.column_stack((_sine(1000.0, 0.12, amp=0.05), _sine(1000.0, 0.12, amp=0.05)))
    proc.set_call_trim_db(8.0)  # 8 + 8 = 16 -> clamped to +12 dB (+4 dB effective trim)

    outputs = [proc.process(tone[i : i + block]) for i in range(0, tone.shape[0], block)]
    full_out = np.vstack(outputs)
    in_rms = compute_rms(tone[:block])
    first_gain_db = _db(compute_rms(full_out[:block]) / in_rms)
    # Midway through 30 ms ramp (first 10.7 ms), gain is strictly between +8 and +12 dB.
    assert 8.0 < first_gain_db < 11.8
    # After > 60 ms, gain settles cleanly at the clamped +12.0 dB ceiling.
    settled_gain_db = _db(compute_rms(full_out[-2048:]) / compute_rms(tone[-2048:]))
    assert settled_gain_db == pytest.approx(12.0, abs=0.25)

    # Reset snaps current_trim_gain directly to target_trim_gain.
    proc.set_call_trim_db(-8.0)
    proc.reset()
    immediate = proc.process(tone[:block])
    assert _db(compute_rms(immediate) / in_rms) == pytest.approx(0.0, abs=0.25)


def test_metering_disabled_skips_ring_and_enabled_calibrates_pre_post_sines() -> None:
    proc = EnhancerProcessor(
        settings=SoundEnhancerSettings(enabled=True, volume_db=6.0),
        sample_rate_hz=SAMPLE_RATE_HZ,
    )
    proc.set_call_trim_db(3.0)
    amp = 0.2
    speech_tone = _sine(1500.0, 0.1, amp=amp)
    stereo_speech = np.column_stack((speech_tone, speech_tone))

    assert proc.metering_enabled is False
    proc.process(stereo_speech)
    assert proc.feature_ring.write_index == 0

    proc.set_metering_enabled(True)
    cursor = proc.feature_ring.write_index
    for start in range(0, stereo_speech.shape[0], 512):
        proc.process(stereo_speech[start : start + 512])
    batch, cursor, overrun = proc.feature_ring.read_since(cursor)
    assert overrun is False
    assert len(batch) > 0

    expected_energy = 0.5 * (amp**2)
    # Last blocks are steady state; volume_db and call_trim_db must NOT affect post_energy.
    assert float(batch.pre_energy[-1]) == pytest.approx(expected_energy, rel=0.05)
    assert float(batch.post_energy[-1]) == pytest.approx(expected_energy, rel=0.05)
    assert float(batch.post_peak[-1]) == pytest.approx(amp, rel=0.05)
    ratio_1500 = float(batch.speech_band_energy[-1]) / float(batch.pre_energy[-1])
    assert ratio_1500 > 0.8

    # Ringback 425 Hz must fall well below the 0.06 speech band ratio gate.
    ring_tone = _sine(425.0, 0.1, amp=amp)
    stereo_ring = np.column_stack((ring_tone, ring_tone))
    for start in range(0, stereo_ring.shape[0], 512):
        proc.process(stereo_ring[start : start + 512])
    ring_batch, _, _ = proc.feature_ring.read_since(cursor)
    ratio_425 = float(ring_batch.speech_band_energy[-1]) / float(ring_batch.pre_energy[-1])
    assert ratio_425 < 0.03


def test_enhancer_processor_concurrent_updates_are_thread_safe() -> None:
    proc = EnhancerProcessor(
        settings=SoundEnhancerSettings(enabled=True, volume_db=0.0),
        sample_rate_hz=SAMPLE_RATE_HZ,
    )
    chunk = np.column_stack((_sine(1000.0, 0.01, amp=0.35), _sine(1500.0, 0.01, amp=0.35)))
    errors: list[BaseException] = []
    stop_event = threading.Event()

    def _audio_worker() -> None:
        try:
            for _ in range(150):
                out = proc.process(chunk)
                assert np.all(np.isfinite(out))
                assert float(np.max(np.abs(out))) <= 1.0
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop_event.set()

    def _trim_worker() -> None:
        try:
            idx = 0
            while not stop_event.is_set() and idx < 200:
                proc.set_call_trim_db(float((idx % 13) - 6))
                _ = proc.call_trim_db
                idx += 1
        except BaseException as exc:
            errors.append(exc)

    def _metering_worker() -> None:
        try:
            idx = 0
            while not stop_event.is_set() and idx < 200:
                proc.set_metering_enabled(idx % 2 == 0)
                _ = proc.metering_enabled
                idx += 1
        except BaseException as exc:
            errors.append(exc)

    def _settings_worker() -> None:
        try:
            idx = 0
            while not stop_event.is_set() and idx < 100:
                proc.update_settings(
                    SoundEnhancerSettings(
                        enabled=(idx % 5 != 0),
                        clarity=float(idx % 10),
                        dynamic_boost=float(idx % 8),
                        volume_db=float((idx % 9) - 4),
                    )
                )
                idx += 1
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_audio_worker),
        threading.Thread(target=_trim_worker),
        threading.Thread(target=_metering_worker),
        threading.Thread(target=_settings_worker),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
        assert not thread.is_alive()

    assert errors == []


def test_separate_lr_eq_processes_8khz_band_independently() -> None:
    tone = _sine(8000.0, 0.3, amp=0.15)
    stereo = np.column_stack((tone, tone))
    settings = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={8000: 7.0},
        eq_right_db={8000: -7.0},
    )
    out = apply_enhancer(stereo, settings, sample_rate_hz=SAMPLE_RATE_HZ)
    skip = SAMPLE_RATE_HZ // 20
    in_rms = compute_rms(tone[skip:])
    assert _db(compute_rms(out[skip:, 0]) / in_rms) == pytest.approx(7.0, abs=0.6)
    assert _db(compute_rms(out[skip:, 1]) / in_rms) == pytest.approx(-7.0, abs=0.6)

