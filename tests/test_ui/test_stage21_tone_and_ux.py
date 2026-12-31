"""Offscreen tests for Stage 21: VolumeGuard, catch-trial hint, audiogram card, 7-band UI."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.fake_live_stream import FakeLiveStream
from speechclarity.audio.volume import FakeVolumeController, VolumeControlError
from speechclarity.config import DATASET_DIR, DEFAULT_BANDS_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.models import (
    ACTIVE_ENHANCER_FILENAME,
    SessionSettings,
    SoundEnhancerSettings,
)
from speechclarity.ui.main import MainWindow, create_application
from speechclarity.ui.test_view import TestView
from speechclarity.ui.volume_guard import VolumeGuard


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def test_volume_guard_target_lock_mute_restore_and_error_safety() -> None:
    ctrl = FakeVolumeController(initial_percent=80.0, muted=True)
    guard = VolumeGuard(ctrl, target_percent=50.0)

    saved = guard.lock()
    assert saved is not None
    assert saved.percent == pytest.approx(80.0)
    assert saved.muted is True
    assert ctrl.get_volume().percent == pytest.approx(50.0)
    assert ctrl.get_volume().muted is False
    assert guard.badge_text() == "Громкость зафиксирована: 50%"

    ctrl.set_volume_percent(15.0)
    guard.ensure_locked()
    assert ctrl.get_volume().percent == pytest.approx(50.0)

    assert guard.restore() is True
    assert ctrl.get_volume().percent == pytest.approx(80.0)
    assert ctrl.get_volume().muted is True
    assert guard.is_locked is False
    assert guard.badge_text() is None

    class BrokenVolumeController:
        def is_available(self) -> bool:
            return True

        def get_volume(self):
            raise VolumeControlError("COM error")

        def set_volume_percent(self, percent: float):
            raise VolumeControlError("COM error")

        def set_mute(self, muted: bool) -> None:
            raise VolumeControlError("COM error")

    broken_guard = VolumeGuard(BrokenVolumeController())
    assert broken_guard.lock() is None
    assert broken_guard.restore() is False


def test_test_view_catch_trial_shows_gentle_hint_and_clears_next_step(qapp) -> None:
    backend = FakeAudioBackend()
    view = TestView(backend, minimal=True)
    view.start_tone_session(
        SessionSettings(ear_mode="separate"),
        config=ToneSweepConfig(
            bands_hz=(1000, 2000, 3000, 4000, 6000, 8000, 500),
            catch_trials_count=3,
            retest_1khz=True,
            seed=5,
        ),
    )
    assert view.gentle_hint_label.isHidden()

    saw_catch = False
    while view.tone_session is not None and view.tone_session.current_prompt is not None:
        prompt = view.tone_session.current_prompt
        if prompt.is_catch_trial:
            saw_catch = True
            view.heard_button.click()
            assert not view.gentle_hint_label.isHidden()
            hint_low = view.gentle_hint_label.text().lower()
            assert "ничего страшного" in hint_low
            for forbidden in ("дб", "db", "гц", "hz", "ошибка", "неверно"):
                assert forbidden not in hint_low
            # Answering next real prompt clears the hint cleanly.
            view.not_heard_button.click()
            assert view.gentle_hint_label.isHidden()
            break
        view.heard_button.click()
    assert saw_catch is True


def test_details_audiogram_card_computes_half_gain_and_preserves_device(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    window = MainWindow(
        repository=repo,
        audio_backend=backend,
        live_stream=live_stream,
        results_dir=tmp_path,
    )
    window.sound_control_view.set_output_device("Наушники (Sony WH-1000XM5)", "Windows WASAPI")
    window.open_details_view()

    card = window.details_view.audiogram_card
    left_hl = {500: -5.0, 1000: 0.0, 2000: 10.0, 3000: 15.0, 4000: 20.0, 6000: 25.0, 8000: 30.0}
    right_hl = {500: 0.0, 1000: 0.0, 2000: 5.0, 3000: 10.0, 4000: 15.0, 6000: 20.0, 8000: 25.0}
    card.set_values_hl(left_hl, right_hl)
    assert "+12.0" in card.preview_label.text()
    assert "+10.0" in card.preview_label.text()

    card.apply_button.click()
    assert not card.status_label.isHidden()
    assert "half-gain" in card.status_label.text().lower()

    saved = SoundEnhancerSettings.load_json(tmp_path / ACTIVE_ENHANCER_FILENAME)
    assert saved.enabled is True
    assert saved.output_device_name == "Наушники (Sony WH-1000XM5)"
    assert saved.eq_left_db[500] == 0.0
    assert saved.eq_left_db[4000] == pytest.approx(10.0)
    assert saved.eq_left_db[8000] == pytest.approx(12.0)
    assert saved.eq_right_db[8000] == pytest.approx(12.0)
    assert saved.eq_right_db[2000] == pytest.approx(2.5)
    assert saved.measured_eq_db is not None
    assert saved.measured_eq_db["left"][8000] == pytest.approx(12.0)
    assert len(window.sound_control_view.eq_widget.sliders) == 7
    assert window.sound_control_view.eq_widget.gains()[0][8000] == pytest.approx(12.0)

    card.clear_values()
    l_cleared, r_cleared = card.values_hl()
    assert all(l_cleared[b] == 0.0 and r_cleared[b] == 0.0 for b in DEFAULT_BANDS_HZ)
    window.close()


def test_legacy_6_band_profile_loads_into_7_band_main_window(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    legacy = """
    {
      "enabled": true,
      "eq_left_db": {"500": 0.0, "1000": 0.0, "2000": 2.0, "3000": 3.0, "4000": 4.0, "6000": 5.0},
      "eq_right_db": {"500": 0.0, "1000": 0.0, "2000": 1.0, "3000": 2.0, "4000": 3.0, "6000": 4.0},
      "clarity": 3.0,
      "dynamic_boost": 2.0,
      "volume_db": 0.0
    }
    """
    (tmp_path / ACTIVE_ENHANCER_FILENAME).write_text(legacy, encoding="utf-8")
    window = MainWindow(
        repository=repo,
        audio_backend=FakeAudioBackend(),
        live_stream=FakeLiveStream(),
        results_dir=tmp_path,
    )
    sc = window.sound_control_view
    assert sc.loaded_from_disk is True
    assert sc.load_warning is None
    assert len(sc.eq_widget.sliders) == 7
    assert sc.settings.eq_left_db[6000] == pytest.approx(5.0)
    assert sc.settings.eq_left_db[8000] == pytest.approx(0.0)
    window.close()
