"""Tests for Hughson-Westlake tone sweep, catch trials, 1 kHz retest, and half-gain math."""

from __future__ import annotations

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.config import DEFAULT_BANDS_HZ
from speechclarity.core.tone_math import build_profile_from_audiogram, half_gain_from_loss_db
from speechclarity.core.tone_session import (
    ISO226_OFFSET_DB,
    ToneSweepConfig,
    ToneSweepSession,
    generate_pulsed_tone,
)


def test_generate_pulsed_tone_channel_isolation_and_no_clipping() -> None:
    left = generate_pulsed_tone(4000, -2.0, ear="left")
    assert left.ndim == 2 and left.shape[1] == 2
    assert float(np.max(np.abs(left[:, 0]))) > 0.0
    assert float(np.max(np.abs(left[:, 1]))) == 0.0
    assert float(np.max(np.abs(left))) <= 1.0

    right = generate_pulsed_tone(8000, -12.0, ear="right")
    assert float(np.max(np.abs(right[:, 0]))) == 0.0
    assert float(np.max(np.abs(right[:, 1]))) > 0.0
    assert float(np.max(np.abs(right))) <= 1.0


def test_tone_sweep_order_and_every_click_changes_state() -> None:
    backend = FakeAudioBackend()
    cfg = ToneSweepConfig(bands_hz=(1000, 4000))
    session = ToneSweepSession(ear_mode="separate", config=cfg, audio_backend=backend)
    assert session.total_steps == 4

    seen_order: list[tuple[str, int]] = []
    prompt = session.play_current(blocking=False)
    while prompt is not None:
        key = (prompt.ear, prompt.band_hz)
        if not seen_order or seen_order[-1] != key:
            seen_order.append(key)
        prev_level = prompt.level_dbfs
        prev_step = prompt.step_index
        heard = prompt.level_dbfs >= -30.0
        next_prompt = session.submit_response(heard)
        if next_prompt is not None:
            assert next_prompt.step_index != prev_step or next_prompt.level_dbfs != prev_level
            session.play_current(blocking=False)
        prompt = next_prompt

    assert seen_order == [
        ("left", 1000),
        ("left", 4000),
        ("right", 1000),
        ("right", 4000),
    ]
    assert session.is_finished is True
    assert session.progress_fraction() == 1.0


def test_tone_sweep_7_bands_half_gain_without_artificial_cut_and_retest() -> None:
    true_thresholds = {
        500: -50.0,   # Dominant low frequency -> 0.0 dB (no artificial cut!)
        1000: -38.0,
        2000: -34.0,
        3000: -30.0,
        4000: -16.0,  # Dip -> positive half-gain boost
        6000: -26.0,
        8000: -14.0,  # 7th band dip -> positive half-gain boost
    }
    session = ToneSweepSession(ear_mode="separate", config=ToneSweepConfig(start_dbfs=-56.0))
    catch_seen = 0
    retest_ears: set[str] = set()
    prompt = session.next_prompt()
    while prompt is not None:
        if prompt.is_catch_trial:
            catch_seen += 1
            assert float(np.max(np.abs(prompt.audio))) == 0.0
            assert 300 <= prompt.pre_delay_ms <= 800
            prompt = session.submit_response(False)
            continue
        if prompt.is_retest:
            retest_ears.add(prompt.ear)
            assert prompt.band_hz == 1000
        heard = prompt.level_dbfs >= true_thresholds[prompt.band_hz]
        prompt = session.submit_response(heard)

    assert 3 <= catch_seen <= 4
    assert retest_ears == {"left", "right"}
    assert session.false_alarm_rate == 0.0
    assert set(session.retest_deltas_db.keys()) == {"left", "right"}

    profile = session.build_profile("Sony WH-1000XM5")
    assert len(profile.bands) == 14
    assert profile.metrics.confidence_score == 1.0
    assert profile.metrics.false_alarm_rate == 0.0
    assert profile.metrics.din_srt_db_snr is None

    left = {b.band_hz: b for b in profile.bands if b.ear == "left"}
    assert left[4000].recommended_gain_db > 0.0
    assert left[8000].recommended_gain_db > 0.0
    assert left[500].recommended_gain_db == 0.0
    assert all(b.recommended_gain_db >= 0.0 for b in profile.bands)
    for hz in (500, 4000, 8000):
        assert abs(session.thresholds_dbfs[("left", hz)] - true_thresholds[hz]) <= 6.0


def test_hughson_westlake_ascending_2_of_3_criterion() -> None:
    cfg = ToneSweepConfig(
        bands_hz=(1000,),
        start_dbfs=-48.0,
        coarse_step_db=8.0,
        fine_down_db=10.0,
        fine_up_db=5.0,
        catch_trials_count=0,
        retest_1khz=False,
    )
    session = ToneSweepSession(ear_mode="binaural", config=cfg)
    prompt = session.next_prompt()
    levels_heard_ascending: list[float] = []
    # Consistent listener at -24 dBFS: misses -48,-40,-32; hears -24 (hit 1);
    # drops -34 (miss) -> -29 (miss) -> -24 (hit 2, 2/2 ascending -> done!).
    while prompt is not None:
        heard = prompt.level_dbfs >= -24.0
        if heard:
            levels_heard_ascending.append(prompt.level_dbfs)
        prompt = session.submit_response(heard)

    assert session.thresholds_dbfs[("binaural", 1000)] == pytest.approx(-24.0)
    assert session.hw_history[("binaural", 1000)][-24.0] == (2, 2)
    assert len(levels_heard_ascending) == 2


def test_catch_trial_false_alarms_and_retest_delta_reduce_confidence() -> None:
    cfg = ToneSweepConfig(
        bands_hz=(1000, 2000, 3000, 4000, 6000, 8000, 500),
        start_dbfs=-48.0,
        catch_trials_count=4,
        retest_1khz=True,
        seed=12,
    )
    session = ToneSweepSession(ear_mode="separate", config=cfg)
    prompt = session.next_prompt()
    fa_triggered = 0
    while prompt is not None:
        if prompt.is_catch_trial:
            reply = fa_triggered < 2  # 2 false alarms out of 4
            fa_triggered += 1
            prompt = session.submit_response(reply)
            assert session.last_was_false_alarm is reply
            continue
        target = -18.0 if (prompt.is_retest and prompt.ear == "left") else -36.0
        prompt = session.submit_response(prompt.level_dbfs >= target)

    assert session.catch_trials_total == 4
    assert session.catch_false_alarms == 2
    assert session.false_alarm_rate == pytest.approx(0.5)
    assert session.retest_deltas_db["left"] > 10.0

    profile = session.build_profile()
    assert profile.metrics.false_alarm_rate == pytest.approx(0.5)
    assert profile.metrics.confidence_score < 0.7


def test_tone_sweep_all_not_heard_finishes_at_max_dbfs() -> None:
    cfg = ToneSweepConfig(bands_hz=(1000, 4000), start_dbfs=-48.0, max_dbfs=-2.0)
    session = ToneSweepSession(ear_mode="binaural", config=cfg)
    prompt = session.next_prompt()
    steps = 0
    while prompt is not None:
        steps += 1
        prompt = session.submit_response(False)
        assert steps <= 20

    assert session.is_finished is True
    assert session.thresholds_dbfs[("binaural", 1000)] == pytest.approx(-2.0)
    assert session.thresholds_dbfs[("binaural", 4000)] == pytest.approx(-2.0)


def test_tone_sweep_iso226_normal_hearing_yields_flat_profile() -> None:
    session = ToneSweepSession(ear_mode="separate")
    base_dbfs = -40.0
    for ear in ("left", "right"):
        for band_hz, offset_db in ISO226_OFFSET_DB.items():
            session.thresholds_dbfs[(ear, band_hz)] = base_dbfs + offset_db

    profile = session.build_profile("Sony WH-1000XM5")
    assert len(profile.bands) == 14
    assert all(band.recommended_gain_db == 0.0 for band in profile.bands)


def test_tone_sweep_shared_reference_preserves_lr_asymmetry_without_cut() -> None:
    session = ToneSweepSession(ear_mode="separate")
    base_dbfs = -40.0
    for band_hz, offset_db in ISO226_OFFSET_DB.items():
        session.thresholds_dbfs[("left", band_hz)] = base_dbfs + offset_db
        session.thresholds_dbfs[("right", band_hz)] = base_dbfs + offset_db + 10.0

    profile = session.build_profile("Sony WH-1000XM5")
    left = {b.band_hz: b.recommended_gain_db for b in profile.bands if b.ear == "left"}
    right = {b.band_hz: b.recommended_gain_db for b in profile.bands if b.ear == "right"}
    for band_hz in ISO226_OFFSET_DB:
        assert left[band_hz] == pytest.approx(0.0)
        assert right[band_hz] == pytest.approx(5.0)  # Exact half-gain of 10 dB difference


def test_build_profile_from_audiogram_half_gain_no_cut() -> None:
    assert half_gain_from_loss_db(-5.0) == 0.0
    assert half_gain_from_loss_db(0.0) == 0.0
    assert half_gain_from_loss_db(15.0) == pytest.approx(7.5)
    assert half_gain_from_loss_db(40.0) == pytest.approx(12.0)  # Clamped at +12 dB

    left_hl = {500: -5.0, 1000: 0.0, 2000: 10.0, 3000: 15.0, 4000: 20.0, 6000: 25.0, 8000: 30.0}
    right_hl = {500: 0.0, 1000: 5.0, 2000: 5.0, 3000: 10.0, 4000: 10.0, 6000: 20.0, 8000: 20.0}
    profile = build_profile_from_audiogram(left_hl, right_hl, headphones_model="AirPods Pro")
    assert len(profile.bands) == len(DEFAULT_BANDS_HZ) * 2
    left = {b.band_hz: b.recommended_gain_db for b in profile.bands if b.ear == "left"}
    right = {b.band_hz: b.recommended_gain_db for b in profile.bands if b.ear == "right"}
    assert left[500] == 0.0
    assert left[4000] == pytest.approx(10.0)
    assert left[8000] == pytest.approx(12.0)
    assert right[1000] == pytest.approx(2.5)
    assert right[8000] == pytest.approx(10.0)
