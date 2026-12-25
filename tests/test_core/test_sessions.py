"""Tests for DINSession and AXSession protocols without UI."""

from __future__ import annotations

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.config import DATASET_DIR, MAX_REPLAYS_PER_TRIAL
from speechclarity.core.ax_session import AXConfig, AXSession, ReplayLimitExceededError
from speechclarity.core.din_session import DINConfig, DINSession
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SessionSettings


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def test_din_session_practice_response_normalization_and_channel_isolation(
    repo: StimulusRepository,
) -> None:
    backend = FakeAudioBackend()
    settings = SessionSettings(ear_mode="separate", telephone_filter_300_3400hz=True)
    din = DINSession(
        repo,
        settings,
        config=DINConfig(num_trials=4, practice_trials=2, start_snr_db=4.0),
        audio_backend=backend,
        seed=10,
    )

    # Practice trials are played but excluded from recorded DINTrials
    for _ in range(2):
        prompt = din.play_current()
        assert prompt.is_practice
        assert din.submit_response(prompt.target_digits) is None
    assert len(din.trials) == 0

    # Active trials normalize spaces/hyphens in user response
    prompt = din.play_current()
    assert not prompt.is_practice
    spaced = " - ".join(prompt.target_digits)
    trial = din.submit_response(spaced)
    assert trial is not None
    assert trial.is_correct is True
    assert trial.user_response == prompt.target_digits

    # Check strict L/R channel isolation on recorded audio
    last_played = backend.played[-1]
    assert np.max(np.abs(last_played.audio)) <= 1.0
    if prompt.ear == "left":
        assert last_played.peak_right == 0.0
        assert last_played.peak_left > 0.0
    else:
        assert last_played.peak_left == 0.0
        assert last_played.peak_right > 0.0


def test_ax_session_staircase_counts_for_6_and_12_per_ear(repo: StimulusRepository) -> None:
    settings_6 = SessionSettings(ear_mode="separate", separate_voice_staircases=False)
    ax_6 = AXSession(repo, settings_6)
    assert len(ax_6.staircases) == 12  # 6 bands * 2 ears

    settings_12 = SessionSettings(ear_mode="separate", separate_voice_staircases=True)
    ax_12 = AXSession(repo, settings_12)
    assert len(ax_12.staircases) == 24  # 6 bands * 2 voices * 2 ears

    settings_bin = SessionSettings(ear_mode="binaural", separate_voice_staircases=False)
    ax_bin = AXSession(repo, settings_bin)
    assert len(ax_bin.staircases) == 6


def test_ax_session_replay_limit_and_catch_trial_isolation(repo: StimulusRepository) -> None:
    backend = FakeAudioBackend()
    settings = SessionSettings(ear_mode="binaural", bands_hz=[4000])
    ax = AXSession(
        repo,
        settings,
        config=AXConfig(catch_trial_ratio=0.28, max_replays=MAX_REPLAYS_PER_TRIAL),
        audio_backend=backend,
        seed=7,
    )

    prompt = ax.play_current()
    assert prompt.can_replay is True
    replayed = ax.replay_current()
    assert replayed.replays_used == 1
    assert replayed.can_replay is False
    assert len(backend.played) == 2

    with pytest.raises(ReplayLimitExceededError):
        ax.replay_current()

    trial = ax.submit_answer("same" if prompt.is_same_pair else "different")
    assert trial.replays_used == 1

    # Run enough trials to verify catch trials never advance the staircase
    sc = next(iter(ax.staircases.values()))
    while not ax.is_finished:
        p = ax.play_current()
        before = sc.trials_completed
        ax.submit_answer("same" if p.is_same_pair else "different")
        if p.is_same_pair:
            assert sc.trials_completed == before
        else:
            assert sc.trials_completed == before + 1

    catch_count = sum(1 for t in ax.trials if t.is_same_pair)
    # Catch ratio stays within the target 25-30% band (small tolerance for tiny single-band runs)
    assert 0.20 <= catch_count / len(ax.trials) <= 0.35


def test_din_unheard_response_increases_snr(repo: StimulusRepository) -> None:
    backend = FakeAudioBackend()
    settings = SessionSettings(ear_mode="binaural", telephone_filter_300_3400hz=True)
    din = DINSession(
        repo,
        settings,
        config=DINConfig(num_trials=4, practice_trials=0, start_snr_db=4.0),
        audio_backend=backend,
        seed=5,
    )
    first = din.play_current()
    trial = din.submit_response("")
    assert trial is not None
    assert trial.is_correct is False
    assert trial.user_response == ""

    second = din.play_current()
    assert second.snr_db > first.snr_db


def test_ax_unheard_increases_gain_and_does_not_count_as_false_alarm(
    repo: StimulusRepository,
) -> None:
    from speechclarity.core.analyzer import compute_false_alarm_rate

    backend = FakeAudioBackend()
    settings = SessionSettings(ear_mode="binaural", bands_hz=[4000])
    ax = AXSession(
        repo,
        settings,
        config=AXConfig(catch_trial_ratio=0.0, start_gain_db=0.0),
        audio_backend=backend,
        seed=3,
    )
    first = ax.play_current()
    assert not first.is_same_pair
    trial = ax.submit_answer("unheard")
    assert trial.user_answer == "unheard"
    assert trial.is_correct is False

    second = ax.play_current()
    assert second.gain_db > first.gain_db

    # On a same-pair catch trial, 'unheard' must not count as a false alarm
    ax_catch = AXSession(
        repo,
        settings,
        config=AXConfig(catch_trial_ratio=0.30, start_gain_db=0.0),
        audio_backend=backend,
        seed=1,
    )
    saw_catch = False
    for _ in range(10):
        p = ax_catch.play_current()
        if p.is_same_pair:
            t = ax_catch.submit_answer("unheard")
            assert t.is_correct is False
            saw_catch = True
            break
        ax_catch.submit_answer("different")
    assert saw_catch is True
    assert compute_false_alarm_rate(ax_catch.trials) == 0.0


def test_ax_unheard_stops_at_ceiling_and_progress_increases(repo: StimulusRepository) -> None:
    backend = FakeAudioBackend()
    settings = SessionSettings(ear_mode="binaural", bands_hz=[4000])
    ax = AXSession(
        repo,
        settings,
        config=AXConfig(
            catch_trial_ratio=0.0,
            start_gain_db=0.0,
            max_gain_db=24.0,
            max_different_trials_per_staircase=14,
            max_level_streak_to_stop=2,
        ),
        audio_backend=backend,
        seed=9,
    )
    progress_values: list[float] = [ax.progress_fraction()]
    while not ax.is_finished:
        ax.play_current()
        ax.submit_answer("unheard")
        progress_values.append(ax.progress_fraction())

    # 0->4->8->12->16->20->24 (6 steps) + 2 misses at 24 dB = 8 trials (< 14)
    assert len(ax.trials) == 8
    assert ax.thresholds()[("binaural", 4000, "combined")] == 24.0
    assert ax.converged_fraction() == 1.0
    assert progress_values[0] == 0.0
    assert progress_values[-1] == 1.0
    assert all(a <= b for a, b in zip(progress_values, progress_values[1:], strict=False))
