"""Tests for pure-Python automatic tuning sessions (Steps 3, 4, and 5)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sp_signal

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.config import DATASET_DIR, SAMPLE_RATE_HZ
from speechclarity.core.auto_tuning import (
    ClarityABSession,
    DynamicBoostSession,
    VolumeComfortSession,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp import compute_rms


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _asymmetric_settings() -> SoundEnhancerSettings:
    return SoundEnhancerSettings(
        enabled=False,
        eq_left_db={500: -1.0, 1000: 0.0, 2000: 2.0, 3000: 4.0, 4000: 7.0, 6000: 8.0},
        eq_right_db={500: 0.0, 1000: 0.0, 2000: 1.0, 3000: 1.5, 4000: 2.0, 6000: 2.5},
    )


def test_clarity_ab_early_stop_on_same_and_lower(repo: StimulusRepository) -> None:
    session_same = ClarityABSession(repo, _asymmetric_settings(), seed=3)
    prompt = session_same.next_prompt()
    assert prompt.current_level == pytest.approx(0.0)
    assert prompt.candidate_level == pytest.approx(2.0)
    res_same = session_same.submit_response("same")
    assert res_same is not None
    assert res_same.clarity == pytest.approx(0.0)
    assert res_same.rounds == 1
    assert session_same.is_finished

    session_lower = ClarityABSession(repo, _asymmetric_settings(), seed=5)
    p2 = session_lower.next_prompt()
    lower_side = "B" if p2.higher_side == "A" else "A"
    res_lower = session_lower.submit_response(lower_side)
    assert res_lower is not None
    assert res_lower.clarity == pytest.approx(0.0)
    assert res_lower.rounds == 1


def test_clarity_ab_grows_to_max_preserves_lr_and_matches_midband(
    repo: StimulusRepository,
) -> None:
    backend = FakeAudioBackend()
    session = ClarityABSession(repo, _asymmetric_settings(), audio_backend=backend, seed=42)
    mid_bp = sp_signal.butter(
        4, [300.0, 2000.0], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos"
    )

    seen_sides: set[str] = set()
    res = None
    while not session.is_finished:
        prompt = session.next_prompt()
        seen_sides.add(prompt.higher_side)
        audio_a = session.play_variant("A", blocking=False)
        audio_b = session.play_variant("B", blocking=False)
        assert audio_a.ndim == 2 and audio_a.shape[1] == 2
        assert audio_b.ndim == 2 and audio_b.shape[1] == 2
        assert float(np.max(np.abs(audio_a))) <= 1.0
        assert float(np.max(np.abs(audio_b))) <= 1.0
        assert not np.allclose(audio_a[:, 0], audio_a[:, 1])
        rms_mid_a = compute_rms(sp_signal.sosfilt(mid_bp, np.mean(audio_a, axis=1)))
        rms_mid_b = compute_rms(sp_signal.sosfilt(mid_bp, np.mean(audio_b, axis=1)))
        assert rms_mid_a == pytest.approx(rms_mid_b, rel=0.05)
        res = session.submit_response(prompt.higher_side)

    assert res is not None
    assert res.clarity == pytest.approx(10.0)
    assert res.rounds == 5
    assert len(backend.played) == 10
    assert seen_sides == {"A", "B"}


def test_dynamic_boost_comfortable_growth_harsh_rollback_and_cap(
    repo: StimulusRepository,
) -> None:
    base = _asymmetric_settings().model_copy(update={"clarity": 4.0})

    # Immediate comfortable stop at 0.0
    s_ok = DynamicBoostSession(repo, base, seed=1)
    p0 = s_ok.next_prompt()
    assert p0.level == pytest.approx(0.0)
    r_ok = s_ok.submit_response("comfortable")
    assert r_ok is not None and r_ok.dynamic_boost == pytest.approx(0.0)

    # Growth lifts quiet tail relative to 0.0 on the same stimulus, then harsh rolls back by 1.0
    backend = FakeAudioBackend()
    s_grow = DynamicBoostSession(repo, base, audio_backend=backend, seed=1)
    p_base = s_grow.play_current(blocking=False)
    raw_len = repo.load_audio(p_base.stimulus_id).size
    assert p_base.audio.shape[0] > raw_len * 2
    assert float(np.max(np.abs(p_base.audio))) <= 1.0

    # Compare the same stimulus at 0.0 vs 6.0 by rotating a second session to the same round
    assert s_grow.submit_response("too_quiet") is None
    assert s_grow.submit_response("too_quiet") is None if s_grow.next_prompt() else False
    assert s_grow.submit_response("too_quiet") is None if s_grow.next_prompt() else False
    p_high = s_grow.play_current(blocking=False)
    assert p_high.level == pytest.approx(6.0)
    assert float(np.max(np.abs(p_high.audio))) <= 1.0
    s_ref = DynamicBoostSession(repo, base, seed=1)
    s_ref.rounds = p_high.round_index
    p_ref = s_ref.next_prompt()
    assert p_ref.stimulus_id == p_high.stimulus_id
    high_raw_len = repo.load_audio(p_high.stimulus_id).size
    quiet_0 = compute_rms(p_ref.audio[-high_raw_len:])
    quiet_6 = compute_rms(p_high.audio[-high_raw_len:])
    assert quiet_6 > quiet_0 * 1.25

    r_harsh = s_grow.submit_response("too_harsh")
    assert r_harsh is not None and r_harsh.dynamic_boost == pytest.approx(5.0)

    # Cap at 10.0 when listener keeps requesting too_quiet
    s_cap = DynamicBoostSession(repo, base, seed=2)
    r_cap = None
    while not s_cap.is_finished:
        s_cap.next_prompt()
        r_cap = s_cap.submit_response("too_quiet")
    assert r_cap is not None and r_cap.dynamic_boost == pytest.approx(10.0)


def test_volume_comfort_staircase_refinement_clamps_and_rms(
    repo: StimulusRepository,
) -> None:
    base = _asymmetric_settings().model_copy(update={"clarity": 2.0, "dynamic_boost": 2.0})
    backend = FakeAudioBackend()
    session = VolumeComfortSession(repo, base, audio_backend=backend, seed=9)

    p0 = session.play_current(blocking=False)
    assert p0.volume_db == pytest.approx(-4.0)
    rms_start = compute_rms(p0.audio)

    # Coarse step +2.0 dB
    assert session.submit_response("louder") is None
    p1 = session.play_current(blocking=False)
    assert p1.volume_db == pytest.approx(-2.0)
    rms_louder = compute_rms(p1.audio)
    assert rms_louder > rms_start * 1.15

    # Direction reversal switches to fine step (1.0 dB)
    assert session.submit_response("quieter") is None
    p2 = session.next_prompt()
    assert p2.volume_db == pytest.approx(-3.0)
    res = session.submit_response("comfortable")
    assert res is not None
    assert res.volume_db == pytest.approx(-3.0)
    assert res.rounds == 3

    # Bounds clamping at min_db=-18.0 and max_db=+12.0
    s_low = VolumeComfortSession(repo, base, start_db=-16.0, seed=1)
    for _ in range(3):
        s_low.next_prompt()
        s_low.submit_response("quieter")
    assert s_low.next_prompt().volume_db == pytest.approx(-18.0)

    s_high = VolumeComfortSession(repo, base, start_db=10.0, seed=1)
    for _ in range(3):
        s_high.next_prompt()
        s_high.submit_response("louder")
    assert s_high.next_prompt().volume_db == pytest.approx(12.0)


def test_clarity_dynamic_combined_ab_session(repo: StimulusRepository) -> None:
    from speechclarity.core.auto_tuning import COMBINED_AB_PRESETS, ClarityDynamicABSession

    backend = FakeAudioBackend()
    session = ClarityDynamicABSession(
        repo, _asymmetric_settings(), audio_backend=backend, seed=11
    )
    p0 = session.next_prompt()
    assert p0.current_pair == COMBINED_AB_PRESETS[0]
    assert p0.candidate_pair == COMBINED_AB_PRESETS[1]
    assert session.play_variant("A", blocking=False).shape[1] == 2
    assert session.play_variant("B", blocking=False).shape[1] == 2

    # Advance once, then stop on "same"
    assert session.submit_response(p0.higher_side) is None
    p1 = session.next_prompt()
    assert p1.current_pair == COMBINED_AB_PRESETS[1]
    res = session.submit_response("same")
    assert res is not None
    assert (res.clarity, res.dynamic_boost) == COMBINED_AB_PRESETS[1]
    assert res.rounds == 2
