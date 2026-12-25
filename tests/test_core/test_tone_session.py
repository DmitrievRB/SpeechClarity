"""Tests for sequential pure-tone hearing threshold sweep session."""

from __future__ import annotations

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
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

    right = generate_pulsed_tone(500, -12.0, ear="right")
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


def test_tone_sweep_converges_with_boost_for_dip_and_cut_for_dominant_low() -> None:
    true_thresholds = {
        500: -50.0,   # Dominant low frequency -> should get negative cut
        1000: -38.0,
        2000: -34.0,
        3000: -30.0,
        4000: -16.0,  # Dip -> should get positive boost
        6000: -26.0,
    }
    session = ToneSweepSession(ear_mode="separate", config=ToneSweepConfig(start_dbfs=-56.0))
    prompt = session.next_prompt()
    while prompt is not None:
        heard = prompt.level_dbfs >= true_thresholds[prompt.band_hz]
        prompt = session.submit_response(heard)

    profile = session.build_profile("Walker WBT-83")
    assert len(profile.bands) == 12
    assert profile.metrics.confidence_score == 1.0
    assert profile.metrics.din_srt_db_snr is None

    left = {b.band_hz: b for b in profile.bands if b.ear == "left"}
    assert left[4000].recommended_gain_db > 0.0
    assert left[500].recommended_gain_db < 0.0
    assert abs(session.thresholds_dbfs[("left", 4000)] - (-16.0)) <= 6.0
    assert abs(session.thresholds_dbfs[("left", 500)] - (-50.0)) <= 6.0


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

    profile = session.build_profile("Walker WBT-83")
    assert len(profile.bands) == 12
    assert all(band.recommended_gain_db == 0.0 for band in profile.bands)


def test_tone_sweep_shared_reference_preserves_lr_asymmetry() -> None:
    session = ToneSweepSession(ear_mode="separate")
    base_dbfs = -40.0
    for band_hz, offset_db in ISO226_OFFSET_DB.items():
        session.thresholds_dbfs[("left", band_hz)] = base_dbfs + offset_db
        session.thresholds_dbfs[("right", band_hz)] = base_dbfs + offset_db + 10.0

    profile = session.build_profile("Walker WBT-83")
    left = {b.band_hz: b.recommended_gain_db for b in profile.bands if b.ear == "left"}
    right = {b.band_hz: b.recommended_gain_db for b in profile.bands if b.ear == "right"}
    for band_hz in ISO226_OFFSET_DB:
        assert right[band_hz] > left[band_hz]
        assert right[band_hz] - left[band_hz] >= 2.0
