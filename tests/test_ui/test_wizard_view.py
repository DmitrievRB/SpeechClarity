"""Offscreen PySide6 tests for SignalLampWidget and minimalist 4-step auto wizard."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtWidgets as qw

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.live_stream import FakeLiveStream
from speechclarity.audio.volume import FakeVolumeController
from speechclarity.config import DATASET_DIR, DEFAULT_BANDS_HZ
from speechclarity.core.auto_tuning import COMBINED_AB_PRESETS
from speechclarity.core.speech_tuning_session import SpeechTuningConfig
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.main import MainWindow, create_application
from speechclarity.ui.signal_lamp_widget import SignalLampWidget
from speechclarity.ui.wizard_view import TuningWizardView


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _assert_no_sliders_tables_or_db_text(root: qw.QWidget) -> None:
    assert root.findChildren(qw.QSlider) == []
    assert root.findChildren(qw.QTableWidget) == []
    forbidden = ("дб", "db", "гц", "hz")
    for cls in (qw.QLabel, qw.QPushButton):
        for widget in root.findChildren(cls):
            if widget.isHidden():
                continue
            text = widget.text().lower()
            for token in forbidden:
                assert token not in text, f"Unexpected '{token}' in visible widget: {widget.text()}"


def test_signal_lamp_widget_states_and_caption(qapp) -> None:
    lamp = SignalLampWidget("Вариант A")
    assert lamp.is_lit is False
    assert lamp.label() == "Вариант A"
    assert not lamp.caption_label.isHidden()

    lamp.set_lit(True)
    assert lamp.is_lit is True
    lamp.stop()
    assert lamp.is_lit is False

    lamp.pulse_for(300)
    assert lamp.is_lit is True
    lamp.stop()
    assert lamp.is_lit is False

    lamp.set_label("")
    assert lamp.caption_label.isHidden()


def test_wizard_minimalist_full_4_step_auto_flow_back_and_volume_lock(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    vol = FakeVolumeController(initial_percent=65.0)
    wizard = TuningWizardView(
        repo,
        backend,
        live_stream=live_stream,
        volume_controller=vol,
        results_dir=tmp_path,
    )
    applied: list[SoundEnhancerSettings] = []
    wizard.settings_applied.connect(applied.append)

    assert wizard.stack.count() == 5
    assert live_stream.is_bypassed is False
    assert wizard.bypass_badge.isHidden()
    assert wizard.back_button.isHidden()

    # Start fresh test -> enables bypass, locks system volume, shows Step 1 minimalist UI
    tone_cfg = ToneSweepConfig(bands_hz=(1000, 4000), start_dbfs=-48.0, coarse_step_db=12.0)
    speech_cfg = SpeechTuningConfig(bands_hz=(4000,), trials_per_band_per_ear=2)
    wizard.start_fresh_test(
        headphones_model="Sony WH-1000XM5",
        tone_config=tone_cfg,
        speech_config=speech_cfg,
        seed=7,
    )
    assert live_stream.is_bypassed is True
    assert wizard.is_bypass_active is True
    assert not wizard.bypass_badge.isHidden()
    assert not wizard.volume_badge.isHidden()
    assert "65%" in wizard.volume_badge.text()
    assert wizard.back_button.isHidden()
    assert wizard.current_step() == 0
    assert wizard.eq_step.test_view.signal_lamp.is_lit is True
    _assert_no_sliders_tables_or_db_text(wizard)

    # Simulate accidental volume bump mid-test -> restored on step transition!
    vol.set_volume_percent(25.0)

    # Step 1: complete minimalist L/R tone sweep -> auto-advances to Step 2
    while wizard.current_step() == 0:
        prompt = wizard.eq_step.test_view.tone_session.current_prompt  # type: ignore[union-attr]
        assert prompt is not None
        target = -24.0 if (prompt.ear == "left" and prompt.band_hz == 4000) else -36.0
        if prompt.level_dbfs >= target:
            wizard.eq_step.test_view.heard_button.click()
        else:
            wizard.eq_step.test_view.not_heard_button.click()

    assert wizard.current_step() == 1
    assert not wizard.back_button.isHidden()
    assert vol.get_volume().percent == pytest.approx(65.0)
    assert wizard.settings.clarity == 0.0
    assert wizard.settings.dynamic_boost == 0.0
    assert wizard.settings.volume_db == 0.0
    _assert_no_sliders_tables_or_db_text(wizard)

    # Step 2: 4-AFC clean speech -> left unheard, right correct -> auto-advances to Step 3
    left_4k_before = wizard.settings.eq_left_db[4000]
    right_4k_before = wizard.settings.eq_right_db[4000]
    while wizard.current_step() == 1:
        st_prompt = wizard.speech_tuning_step.session.current_prompt  # type: ignore[union-attr]
        assert st_prompt is not None
        if st_prompt.ear == "left":
            wizard.speech_tuning_step.unheard_button.click()
        else:
            wizard.speech_tuning_step.submit_response(st_prompt.target_text)

    assert wizard.current_step() == 2
    assert wizard.settings.eq_left_db[4000] > left_4k_before
    assert wizard.settings.eq_right_db[4000] == pytest.approx(right_4k_before)
    assert wizard.clarity_dynamic_step.lamp_a.is_lit is True
    assert wizard.clarity_dynamic_step.lamp_b.is_lit is False
    assert wizard.clarity_dynamic_step.is_waiting_for_b is True
    _assert_no_sliders_tables_or_db_text(wizard)

    # Test Back button from Step 3 -> Step 2 (keeps bypass & volume lock!)
    wizard.back_button.click()
    assert wizard.current_step() == 1
    assert live_stream.is_bypassed is True
    assert wizard.volume_guard.is_locked is True
    # Complete Step 2 again
    while wizard.current_step() == 1:
        st_prompt = wizard.speech_tuning_step.session.current_prompt  # type: ignore[union-attr]
        assert st_prompt is not None
        wizard.speech_tuning_step.submit_response(st_prompt.target_text)
    assert wizard.current_step() == 2

    # Trigger scheduled Variant B playback immediately (no sleep) and verify B lights up
    played_before_b = len(backend.played)
    c_prompt = wizard.clarity_dynamic_step.session.current_prompt  # type: ignore[union-attr]
    assert c_prompt is not None
    wizard.clarity_dynamic_step._play_variant_b(wizard.clarity_dynamic_step._play_token, c_prompt)
    assert len(backend.played) == played_before_b + 1
    assert wizard.clarity_dynamic_step.lamp_a.is_lit is False
    assert wizard.clarity_dynamic_step.lamp_b.is_lit is True

    # Step 3: pick higher side twice -> preset index 2, then "Одинаково" -> Step 4
    for _ in range(2):
        prompt_c = wizard.clarity_dynamic_step.session.current_prompt  # type: ignore[union-attr]
        assert prompt_c is not None
        (
            wizard.clarity_dynamic_step.choice_a_button
            if prompt_c.higher_side == "A"
            else wizard.clarity_dynamic_step.choice_b_button
        ).click()
    wizard.clarity_dynamic_step.choice_same_button.click()

    exp_clarity, exp_dyn = COMBINED_AB_PRESETS[2]
    assert wizard.current_step() == 3
    assert wizard.settings.clarity == pytest.approx(exp_clarity)
    assert wizard.settings.dynamic_boost == pytest.approx(exp_dyn)
    assert wizard.volume_step.signal_lamp.is_lit is True
    _assert_no_sliders_tables_or_db_text(wizard)

    # Back from Step 4 -> Step 3 -> advance back to Step 4
    wizard.back_button.click()
    assert wizard.current_step() == 2
    wizard.clarity_dynamic_step.choice_same_button.click()
    assert wizard.current_step() == 3

    # Step 4: adaptive staircase (-4 -> -2 -> -3) with zero dB digits
    wizard.volume_step.louder_button.click()
    wizard.volume_step.quieter_button.click()
    wizard.volume_step.comfortable_button.click()

    assert wizard.current_step() == 4
    assert wizard.settings.volume_db == pytest.approx(-3.0)
    assert wizard.done_step.check_label.text() == "✓"
    assert wizard.done_step.apply_button.text() == "Применить и включить"
    _assert_no_sliders_tables_or_db_text(wizard)

    # Done screen: toggle Было / Стало and apply
    played_done = len(backend.played)
    wizard.done_step.before_button.click()
    wizard.done_step.after_button.click()
    assert len(backend.played) == played_done + 2

    wizard.done_step.apply_button.click()
    assert live_stream.is_bypassed is False
    assert wizard.bypass_badge.isHidden()
    assert wizard.volume_badge.isHidden()
    assert vol.get_volume().percent == pytest.approx(65.0)
    assert len(applied) == 1
    saved = SoundEnhancerSettings.load_json(tmp_path / "active_enhancer.json")
    assert saved.enabled is True
    assert saved.headphones_model == "Sony WH-1000XM5"
    assert saved.volume_db == pytest.approx(-3.0)
    assert saved.measured_eq_db is not None
    assert live_stream.bypass_history == [True, False]
    assert len(live_stream.settings_history) == 1


def test_wizard_resets_saved_extreme_settings_and_restores_bypass_on_cancel(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    extreme = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={b: 10.0 for b in DEFAULT_BANDS_HZ},
        eq_right_db={b: 9.0 for b in DEFAULT_BANDS_HZ},
        clarity=10.0,
        dynamic_boost=10.0,
        volume_db=12.0,
        headphones_model="Sennheiser HD 600",
    )
    extreme.save_json(tmp_path / "active_enhancer.json")

    backend = FakeAudioBackend()
    live_stream = FakeLiveStream(settings=extreme)
    vol = FakeVolumeController(initial_percent=72.0)
    window = MainWindow(
        repository=repo,
        audio_backend=backend,
        live_stream=live_stream,
        volume_controller=vol,
        results_dir=tmp_path,
    )

    assert window.sound_control_view.settings.clarity == pytest.approx(10.0)
    assert window.sound_control_view.settings.volume_db == pytest.approx(12.0)

    # Opening wizard MUST reset all wizard settings to flat 0 and enable bypass.
    window.sound_control_view.wizard_button.click()
    assert window.stack.currentWidget() is window.wizard_view
    assert live_stream.is_bypassed is True
    assert window.wizard_view.settings.eq_left_db == {b: 0.0 for b in DEFAULT_BANDS_HZ}
    assert window.wizard_view.settings.eq_right_db == {b: 0.0 for b in DEFAULT_BANDS_HZ}
    assert window.wizard_view.settings.clarity == 0.0
    assert window.wizard_view.settings.dynamic_boost == 0.0
    assert window.wizard_view.settings.volume_db == 0.0

    # User bumps volume during test, then cancels -> volume restored to 72%
    vol.set_volume_percent(18.0)
    window.wizard_view.close_button.click()
    assert live_stream.is_bypassed is False
    assert vol.get_volume().percent == pytest.approx(72.0)
    assert window.stack.currentWidget() is window.sound_control_view
    assert window.sound_control_view.settings.clarity == pytest.approx(10.0)
    window.close()


def test_wizard_skips_step2_cleanly_when_repository_missing(qapp, tmp_path: Path) -> None:
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    wizard = TuningWizardView(None, backend, live_stream=live_stream, results_dir=tmp_path)

    cfg = ToneSweepConfig(bands_hz=(1000,), start_dbfs=-36.0, coarse_step_db=12.0)
    wizard.start_fresh_test(tone_config=cfg)
    while wizard.current_step() == 0:
        wizard.eq_step.test_view.heard_button.click()

    # Step 2 -> 3 -> 4 auto-skip when repository is None, landing on Done
    assert wizard.current_step() == 4
    wizard.done_step.apply_button.click()
    assert live_stream.is_bypassed is False
    assert (tmp_path / "active_enhancer.json").exists()
