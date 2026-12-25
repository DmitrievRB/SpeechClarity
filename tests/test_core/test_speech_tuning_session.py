"""Tests for express 4-AFC sibilant/consonant speech tuning session."""

from __future__ import annotations

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.config import DATASET_DIR
from speechclarity.core.ax_session import ReplayLimitExceededError
from speechclarity.core.speech_tuning_session import (
    SpeechTuningConfig,
    SpeechTuningSession,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import Manifest, SoundEnhancerSettings


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _band_energy_ratio(
    audio: np.ndarray, sample_rate_hz: int, low_hz: float, high_hz: float
) -> float:
    spectrum = np.abs(np.fft.rfft(audio.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(audio.shape[0], d=1.0 / sample_rate_hz)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    return float(np.sum(spectrum[mask]))


def test_speech_tuning_choices_and_channel_isolation(repo: StimulusRepository) -> None:
    backend = FakeAudioBackend()
    session = SpeechTuningSession(
        repo,
        config=SpeechTuningConfig(trials_per_band_per_ear=4),
        audio_backend=backend,
        seed=11,
    )
    assert session.bands_hz == (2000, 3000, 4000, 6000)
    assert session.total_trials == 32

    seen_voices: set[str] = set()
    seen_ears_bands: set[tuple[str, int]] = set()
    while not session.is_finished:
        prompt = session.play_current(blocking=False)
        assert 3 <= len(prompt.choices) <= 4
        assert len(set(prompt.choices)) == len(prompt.choices)
        assert prompt.target_text in prompt.choices

        assert prompt.audio.ndim == 2 and prompt.audio.shape[1] == 2
        assert prompt.audio.dtype == np.float32
        assert float(np.max(np.abs(prompt.audio))) <= 1.0

        played = backend.played[-1]
        if prompt.ear == "left":
            assert float(np.max(np.abs(prompt.audio[:, 0]))) > 0.0
            assert float(np.max(np.abs(prompt.audio[:, 1]))) == 0.0
            assert played.peak_left > 0.0 and played.peak_right == 0.0
        else:
            assert float(np.max(np.abs(prompt.audio[:, 1]))) > 0.0
            assert float(np.max(np.abs(prompt.audio[:, 0]))) == 0.0
            assert played.peak_right > 0.0 and played.peak_left == 0.0

        seen_voices.add(prompt.voice_gender)
        seen_ears_bands.add((prompt.ear, prompt.band_hz))
        session.submit_response(prompt.target_text)

    assert seen_voices == {"female", "male"}
    assert len(seen_ears_bands) == 8
    assert session.progress_fraction() == 1.0


def test_speech_tuning_filters_only_available_bands(repo: StimulusRepository) -> None:
    subset = [s for s in repo.manifest.stimuli if s.freq_band_hz in (2000, 4000)]
    partial_repo = StimulusRepository(Manifest(stimuli=subset), dataset_dir=DATASET_DIR)
    session = SpeechTuningSession(partial_repo)
    assert session.bands_hz == (2000, 4000)
    assert session.total_trials == 16


def test_speech_tuning_applies_draft_lr_eq_per_ear(repo: StimulusRepository) -> None:
    cfg = SpeechTuningConfig(
        bands_hz=(4000,),
        trials_per_band_per_ear=1,
        pink_noise_snr_db=None,
    )
    flat_session = SpeechTuningSession(
        repo,
        draft_settings=SoundEnhancerSettings(enabled=False),
        config=cfg,
        seed=5,
    )
    boosted_session = SpeechTuningSession(
        repo,
        draft_settings=SoundEnhancerSettings(
            enabled=False,  # Even when disabled, draft L/R EQ must be applied during test.
            eq_left_db={4000: 0.0},
            eq_right_db={4000: 10.0},
        ),
        config=cfg,
        seed=5,
    )

    left_flat = flat_session.next_trial()
    left_boost = boosted_session.next_trial()
    assert left_flat.ear == "left" and left_boost.ear == "left"
    np.testing.assert_allclose(left_flat.audio, left_boost.audio, atol=1e-6)
    flat_session.submit_response(left_flat.target_text)
    boosted_session.submit_response(left_boost.target_text)

    right_flat = flat_session.next_trial()
    right_boost = boosted_session.next_trial()
    assert right_flat.ear == "right" and right_boost.ear == "right"
    e_flat = _band_energy_ratio(right_flat.audio[:, 1], right_flat.sample_rate_hz, 3200.0, 4800.0)
    e_boost = _band_energy_ratio(
        right_boost.audio[:, 1], right_boost.sample_rate_hz, 3200.0, 4800.0
    )
    assert e_boost > e_flat * 4.0


def test_speech_tuning_replay_limit_enforced(repo: StimulusRepository) -> None:
    backend = FakeAudioBackend()
    session = SpeechTuningSession(
        repo,
        config=SpeechTuningConfig(bands_hz=(4000,), trials_per_band_per_ear=1, max_replays=1),
        audio_backend=backend,
        seed=7,
    )
    prompt = session.play_current(blocking=False)
    assert prompt.can_replay is True
    replayed = session.replay_current(blocking=False)
    assert replayed.replays_used == 1
    assert replayed.can_replay is False
    assert len(backend.played) == 2

    with pytest.raises(ReplayLimitExceededError):
        session.replay_current(blocking=False)

    trial = session.submit_response(prompt.target_text)
    assert trial.replays_used == 1


def test_speech_tuning_right_ear_high_freq_dip_gets_targeted_boost(
    repo: StimulusRepository,
) -> None:
    draft = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={500: -1.0, 1000: 0.0, 2000: 0.0, 3000: 1.0, 4000: 2.0, 6000: 1.0},
        eq_right_db={500: -1.0, 1000: 0.0, 2000: 0.0, 3000: 2.0, 4000: 4.0, 6000: 3.0},
    )
    session = SpeechTuningSession(repo, draft_settings=draft, seed=19)

    band_counts: dict[tuple[str, int], int] = {}
    while not session.is_finished:
        prompt = session.next_trial()
        key = (prompt.ear, prompt.band_hz)
        idx = band_counts.get(key, 0)
        band_counts[key] = idx + 1

        wrong = next(c for c in prompt.choices if c != prompt.target_text)
        if key == ("right", 4000):
            # 1 / 4 correct -> accuracy 0.25 (< 0.5) -> +2.0 dB
            answer = prompt.target_text if idx == 0 else wrong
        elif key == ("right", 6000):
            # 2 / 4 correct -> accuracy 0.50 (< 0.75) -> +1.5 dB
            answer = prompt.target_text if idx < 2 else wrong
        else:
            answer = prompt.target_text
        session.submit_response(answer)

    report = session.build_report()
    by_key = {(adj.ear, adj.band_hz): adj for adj in report.adjustments}

    assert by_key[("right", 4000)].accuracy == pytest.approx(0.25)
    assert by_key[("right", 4000)].delta_db == pytest.approx(2.0)
    assert by_key[("right", 4000)].new_gain_db == pytest.approx(6.0)
    assert by_key[("right", 6000)].accuracy == pytest.approx(0.5)
    assert by_key[("right", 6000)].delta_db == pytest.approx(1.5)
    assert by_key[("right", 6000)].new_gain_db == pytest.approx(4.5)

    for band_hz in (2000, 3000, 4000, 6000):
        assert by_key[("left", band_hz)].delta_db == 0.0
    assert by_key[("right", 2000)].delta_db == 0.0
    assert by_key[("right", 3000)].delta_db == 0.0

    for adj in report.adjustments:
        assert -4.0 <= adj.delta_db <= 4.0
        assert -12.0 <= adj.new_gain_db <= 12.0

    assert {(a.ear, a.band_hz) for a in report.changed_bands} == {
        ("right", 4000),
        ("right", 6000),
    }
    assert report.tuned_settings.eq_left_db == draft.eq_left_db
    assert report.tuned_settings.eq_right_db[500] == -1.0
    assert report.tuned_settings.eq_right_db[4000] == pytest.approx(6.0)
    assert report.tuned_settings.eq_right_db[6000] == pytest.approx(4.5)
    assert "4000" in report.summary_text and "6000" in report.summary_text
    assert sum(sum(row.values()) for row in by_key[("right", 4000)].confusion_matrix.values()) == 4


def test_speech_tuning_gentle_reduction_on_perfect_accuracy_with_high_gain(
    repo: StimulusRepository,
) -> None:
    draft = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={2000: 0.0, 3000: 5.9, 4000: 6.0, 6000: 8.5},
        eq_right_db={2000: 0.0, 3000: 2.0, 4000: 11.0, 6000: 7.0},
    )
    baseline = {
        "left": dict(draft.eq_left_db),
        "right": {2000: 0.0, 3000: 2.0, 4000: 7.5, 6000: 7.0},
    }
    session = SpeechTuningSession(
        repo,
        draft_settings=draft,
        baseline_eq_db=baseline,
        seed=23,
    )

    while not session.is_finished:
        prompt = session.next_trial()
        session.submit_response(prompt.target_text)

    report = session.build_report()
    by_key = {(adj.ear, adj.band_hz): adj for adj in report.adjustments}

    assert by_key[("left", 3000)].delta_db == 0.0
    assert by_key[("left", 4000)].delta_db == pytest.approx(-1.0)
    assert by_key[("left", 4000)].new_gain_db == pytest.approx(5.0)
    assert by_key[("left", 6000)].delta_db == pytest.approx(-1.0)
    assert by_key[("left", 6000)].new_gain_db == pytest.approx(7.5)
    assert by_key[("right", 4000)].delta_db == pytest.approx(-1.0)
    assert by_key[("right", 4000)].new_gain_db == pytest.approx(10.0)
    assert by_key[("right", 6000)].delta_db == pytest.approx(-1.0)
    assert by_key[("right", 6000)].new_gain_db == pytest.approx(6.0)


def test_speech_tuning_respects_delta_and_absolute_gain_clamps(
    repo: StimulusRepository,
) -> None:
    draft = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={4000: 11.0},
        eq_right_db={4000: 7.5},
    )
    baseline = {
        "left": {500: 0.0, 1000: 0.0, 2000: 0.0, 3000: 0.0, 4000: 11.0, 6000: 0.0},
        "right": {500: 0.0, 1000: 0.0, 2000: 0.0, 3000: 0.0, 4000: 4.0, 6000: 0.0},
    }
    session = SpeechTuningSession(
        repo,
        draft_settings=draft,
        baseline_eq_db=baseline,
        config=SpeechTuningConfig(bands_hz=(4000,), trials_per_band_per_ear=4),
        seed=31,
    )
    while not session.is_finished:
        session.next_trial()
        session.submit_response("")  # Unheard -> 0% accuracy -> +2.0 dB requested

    report = session.build_report()
    by_key = {(adj.ear, adj.band_hz): adj for adj in report.adjustments}
    # Clamped to max_gain_db = +12.0
    assert by_key[("left", 4000)].new_gain_db == pytest.approx(12.0)
    assert by_key[("left", 4000)].delta_db == pytest.approx(1.0)
    # Clamped to baseline (4.0) + max_delta_db (4.0) = 8.0
    assert by_key[("right", 4000)].new_gain_db == pytest.approx(8.0)
    assert by_key[("right", 4000)].delta_db == pytest.approx(0.5)


def test_speech_tuning_default_has_no_pink_noise() -> None:
    assert SpeechTuningConfig().pink_noise_snr_db is None
