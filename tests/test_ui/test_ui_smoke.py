"""Offscreen UI smoke tests for TestView, MainWindow, and run_smoke_cycle."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.live_stream import FakeLiveStream
from speechclarity.config import DATASET_DIR, DEFAULT_HEADPHONES_MODEL
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.call_level import CALL_AUTO_LEVEL_FILENAME
from speechclarity.domain.models import (
    ACTIVE_ENHANCER_FILENAME,
    HearingProfile,
    SessionSettings,
    SoundEnhancerSettings,
)
from speechclarity.ui.main import MainWindow, create_application, run_smoke_cycle
from speechclarity.ui.test_view import TestView


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


def test_test_view_tone_flow_signal_indicator_and_auto_step(qapp) -> None:
    backend = FakeAudioBackend()
    view = TestView(backend)
    completed: list[HearingProfile] = []
    view.test_completed.connect(completed.append)

    settings = SessionSettings(ear_mode="binaural", headphones_model=DEFAULT_HEADPHONES_MODEL)
    cfg = ToneSweepConfig(bands_hz=(1000, 4000), start_dbfs=-48.0, coarse_step_db=8.0)
    view.start_tone_session(settings, config=cfg)

    assert "1000 Гц" in view.progress_label.text()
    assert "идёт звук" in view.signal_indicator.text()
    assert view.level_bar.value() == -48

    # Clicking "Не слышу" immediately boosts level by +8 dB
    view.not_heard_button.click()
    assert view.level_bar.value() == -40
    assert len(backend.played) == 2

    # Replay keeps level unchanged
    view.replay_button.click()
    assert view.level_bar.value() == -40
    assert len(backend.played) == 3

    # Auto-step checkbox triggers ascending tick cleanly
    view.auto_step_checkbox.setChecked(True)
    view._on_auto_step_tick()
    assert view.level_bar.value() == -32
    view.auto_step_checkbox.setChecked(False)

    while not completed:
        assert view.tone_session is not None and view.tone_session.current_prompt is not None
        if view.tone_session.current_prompt.level_dbfs >= -24.0:
            view.heard_button.click()
        else:
            view.not_heard_button.click()

    assert len(completed) == 1
    assert len(completed[0].bands) == 4  # binaural -> left & right for 2 bands


def test_main_window_starts_on_sound_control_without_legacy_views(qapp, tmp_path: Path) -> None:
    window = MainWindow(
        audio_backend=FakeAudioBackend(),
        live_stream=FakeLiveStream(),
        dataset_dir=DATASET_DIR,
        results_dir=tmp_path,
    )
    assert window.stack.currentWidget() is window.sound_control_view
    assert window.stack.count() == 3
    assert not hasattr(window, "calibration_view")
    assert not hasattr(window, "report_view")
    window.close()


def test_run_smoke_cycle_persists_enhancer_and_call_profile(qapp, tmp_path: Path) -> None:
    saved = run_smoke_cycle(dataset_dir=DATASET_DIR, results_dir=tmp_path)
    assert len(saved) == 2
    assert all(p.exists() for p in saved)
    names = {p.name for p in saved}
    assert names == {ACTIVE_ENHANCER_FILENAME, CALL_AUTO_LEVEL_FILENAME}

    enhancer = SoundEnhancerSettings.load_json(tmp_path / ACTIVE_ENHANCER_FILENAME)
    assert enhancer.enabled is True
    assert enhancer.eq_left_db != enhancer.eq_right_db
