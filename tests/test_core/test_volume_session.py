"""Tests for system volume controller and adaptive volume threshold session."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.volume import FakeVolumeController, WindowsVolumeController
from speechclarity.config import DATASET_DIR
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.core.volume_session import VolumeConfig, VolumeThresholdSession


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def test_fake_volume_controller_clamping_mute_and_history() -> None:
    ctrl = FakeVolumeController(initial_percent=80.0, muted=True)
    state = ctrl.get_volume()
    assert state.percent == 80.0
    assert state.muted is True

    updated = ctrl.set_volume_percent(150.0)
    assert updated.percent == 100.0
    assert updated.muted is False

    low = ctrl.set_volume_percent(-20.0)
    assert low.percent == 0.0
    ctrl.set_mute(True)
    assert ctrl.get_volume().muted is True

    mid = ctrl.set_volume_percent(42.5)
    assert mid.percent == 42.5
    assert mid.muted is False
    assert ctrl.history == [100.0, 0.0, 42.5]


@pytest.mark.parametrize("listener_threshold", [24.0, 45.0])
def test_volume_threshold_session_converges_and_controls_volume(
    repo: StimulusRepository, listener_threshold: float
) -> None:
    backend = FakeAudioBackend()
    ctrl = FakeVolumeController(initial_percent=100.0)
    cfg = VolumeConfig(start_volume_percent=12.0, max_trials=10, min_reversals=2)
    session = VolumeThresholdSession(
        repo,
        volume_controller=ctrl,
        audio_backend=backend,
        config=cfg,
        seed=7,
    )

    while not session.is_finished:
        prompt = session.play_current(blocking=False)
        assert np.max(np.abs(prompt.audio)) <= 1.0
        assert not prompt.target_text.isdigit()
        assert prompt.target_text in prompt.choices
        assert len(prompt.choices) >= 3
        played = backend.played[-1]
        if prompt.ear == "left":
            assert played.peak_right == 0.0
            assert played.peak_left > 0.0
        elif prompt.ear == "right":
            assert played.peak_left == 0.0
            assert played.peak_right > 0.0
        assert ctrl.get_volume().percent == pytest.approx(prompt.volume_percent)
        hears = prompt.volume_percent >= listener_threshold
        response = prompt.target_text if hears else ""
        session.submit_response(response)

    assert len(ctrl.history) >= len(session.trials)
    assert session.trials[0].volume_percent == 12.0
    estimated = session.threshold_volume_percent()
    assert abs(estimated - listener_threshold) <= 10.0

    working = session.recommended_test_volume_percent()
    assert cfg.min_working_volume_percent <= working <= cfg.max_working_volume_percent
    assert working >= min(cfg.max_working_volume_percent, estimated)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Core Audio only")
def test_windows_volume_controller_read_only_smoke() -> None:
    ctrl = WindowsVolumeController()
    assert ctrl.is_available() is True
    state = ctrl.get_volume()
    assert 0.0 <= state.percent <= 100.0
    assert isinstance(state.muted, bool)
