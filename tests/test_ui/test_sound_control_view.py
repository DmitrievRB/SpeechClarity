"""Offscreen PySide6 tests for SoundControlView, EqCurveWidget, and MainWindow v2."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.live_stream import FakeLiveStream
from speechclarity.config import DATASET_DIR, DEFAULT_BANDS_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import (
    BandResult,
    HearingProfile,
    ProfileExportSettings,
    ProfileMetrics,
    SoundEnhancerSettings,
)
from speechclarity.ui.details_view import DetailsView
from speechclarity.ui.enhancer_summary import (
    format_enhancer_summary,
    load_active_enhancer_settings,
)
from speechclarity.ui.eq_curve_widget import EqCurveWidget
from speechclarity.ui.eq_faders_widget import EqFadersWidget
from speechclarity.ui.main import MainWindow, create_application
from speechclarity.ui.sound_control_view import SoundControlView


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _sample_settings(**overrides) -> SoundEnhancerSettings:
    left = {500: -1.0, 1000: 0.0, 2000: 2.0, 3000: 4.0, 4000: 6.0, 6000: 7.5}
    right = {500: 0.0, 1000: 0.5, 2000: 1.0, 3000: 2.0, 4000: 3.0, 6000: 4.5}
    data = {
        "enabled": True,
        "eq_left_db": left,
        "eq_right_db": right,
        "clarity": 6.5,
        "dynamic_boost": 4.0,
        "volume_db": 2.5,
        "headphones_model": "Sony WH-1000XM5",
        "timestamp": datetime(2026, 12, 24, 15, 0, tzinfo=UTC),
        "measured_eq_db": {"left": dict(left), "right": dict(right)},
        "measured_clarity": 6.5,
        "measured_dynamic_boost": 4.0,
        "measured_volume_db": 2.5,
    }
    data.update(overrides)
    return SoundEnhancerSettings(**data)


def _sample_profile() -> HearingProfile:
    left_gains = {500: -0.5, 1000: 0.0, 2000: 2.5, 3000: 4.0, 4000: 6.0, 6000: 7.5}
    right_gains = {500: 0.5, 1000: 0.5, 2000: 1.5, 3000: 2.5, 4000: 3.5, 6000: 4.5}
    bands = [
        BandResult(
            band_hz=freq,
            ear="left",
            voice_gender="combined",
            threshold_db=10.0 + left_gains[freq],
            recommended_gain_db=left_gains[freq],
        )
        for freq in DEFAULT_BANDS_HZ
    ] + [
        BandResult(
            band_hz=freq,
            ear="right",
            voice_gender="combined",
            threshold_db=10.0 + right_gains[freq],
            recommended_gain_db=right_gains[freq],
        )
        for freq in DEFAULT_BANDS_HZ
    ]
    return HearingProfile(
        timestamp=datetime(2026, 12, 24, 16, 0, tzinfo=UTC),
        headphones_model="Sennheiser HD 600",
        settings=ProfileExportSettings(telephone_filter_300_3400hz=False, ear_mode="separate"),
        metrics=ProfileMetrics(confidence_score=1.0),
        bands=bands,
    )


def test_eq_curve_widget_modes_non_destructive_switch_and_reset(qapp) -> None:
    widget = EqCurveWidget()
    events: list[tuple[dict[int, float], dict[int, float]]] = []
    widget.eq_changed.connect(lambda left, right: events.append((left, right)))

    assert len(widget.sliders) == 6
    assert widget.plot_widget.getPlotItem().ctrl.logXCheck.isChecked()
    assert len(widget.plot_widget.listDataItems()) == 2

    # Linked mode moves both ears together.
    widget.sliders[4000].setValue(8)  # +4.0 dB
    left, right = widget.gains()
    assert left[4000] == pytest.approx(4.0)
    assert right[4000] == pytest.approx(4.0)

    # Left-only mode updates only left ear.
    widget.left_radio.setChecked(True)
    widget.sliders[4000].setValue(14)  # +7.0 dB
    left, right = widget.gains()
    assert left[4000] == pytest.approx(7.0)
    assert right[4000] == pytest.approx(4.0)

    # Switching back to L+R must NOT destroy asymmetric ear gains.
    widget.linked_radio.setChecked(True)
    left, right = widget.gains()
    assert left[4000] == pytest.approx(7.0)
    assert right[4000] == pytest.approx(4.0)

    # Right-only reset clears only right ear.
    widget.right_radio.setChecked(True)
    widget.reset_button.click()
    left, right = widget.gains()
    assert left[4000] == pytest.approx(7.0)
    assert right[4000] == pytest.approx(0.0)
    assert len(events) >= 3

    # Curve Y data matches L/R gains.
    _, left_y = widget.left_curve.getData()
    _, right_y = widget.right_curve.getData()
    assert list(left_y)[4] == pytest.approx(7.0)
    assert list(right_y)[4] == pytest.approx(0.0)


def test_eq_curve_widget_linked_preserves_lr_delta_and_indicator(qapp) -> None:
    widget = EqCurveWidget()
    assert widget.is_asymmetric() is False
    assert "симметрич" in widget.lr_status_label.text().lower()

    widget.set_gains(
        {2000: -10.0, 4000: 7.0, 6000: 10.0},
        {2000: -6.0, 4000: 4.0, 6000: 6.0},
        emit=False,
    )
    assert widget.is_asymmetric() is True
    assert widget.max_lr_diff_db() == pytest.approx(4.0)
    assert "индивидуальны" in widget.lr_status_label.text().lower()

    # In linked mode, shifting 4 kHz from 5.5 (tick 11) to 6.5 (tick 13) adds +1.0 to both ears.
    widget.sliders[4000].setValue(13)
    left, right = widget.gains()
    assert left[4000] == pytest.approx(8.0)
    assert right[4000] == pytest.approx(5.0)
    assert left[4000] - right[4000] == pytest.approx(3.0)

    # Upper rail clamp preserves interaural delta and snaps slider to actual mean (10.0 -> tick 20).
    widget.sliders[6000].setValue(24)
    left, right = widget.gains()
    assert left[6000] == pytest.approx(12.0)
    assert right[6000] == pytest.approx(8.0)
    assert left[6000] - right[6000] == pytest.approx(4.0)
    assert widget.sliders[6000].value() == 20

    # Lower rail clamp preserves interaural delta symmetrically.
    widget.sliders[2000].setValue(-24)
    left, right = widget.gains()
    assert left[2000] == pytest.approx(-12.0)
    assert right[2000] == pytest.approx(-8.0)
    assert right[2000] - left[2000] == pytest.approx(4.0)

    # Full linked reset restores symmetry and updates indicator.
    widget.reset_button.click()
    assert widget.is_asymmetric() is False
    assert "симметрич" in widget.lr_status_label.text().lower()


def test_eq_faders_widget_left_right_only_and_independent(qapp) -> None:
    widget = EqFadersWidget()
    events: list[tuple[dict[int, float], dict[int, float]]] = []
    widget.eq_changed.connect(lambda left, right: events.append((left, right)))

    assert len(widget.sliders) == 6
    assert widget.mode() == "left"
    assert not hasattr(widget, "linked_radio")
    assert not hasattr(widget, "plot_widget")

    # Left ear update leaves right ear untouched.
    widget.sliders[4000].setValue(12)  # +6.0 dB
    left, right = widget.gains()
    assert left[4000] == pytest.approx(6.0)
    assert right[4000] == pytest.approx(0.0)

    # Switching to right ear and updating leaves left ear intact.
    widget.right_button.click()
    assert widget.mode() == "right"
    widget.sliders[4000].setValue(-6)  # -3.0 dB
    left, right = widget.gains()
    assert left[4000] == pytest.approx(6.0)
    assert right[4000] == pytest.approx(-3.0)

    # Reset clears both ears cleanly.
    widget.reset_all()
    left, right = widget.gains()
    assert all(v == 0.0 for v in left.values())
    assert all(v == 0.0 for v in right.values())
    assert len(events) >= 3


def test_sound_control_power_toggle_hot_updates_and_autosave(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    view = SoundControlView(repo, backend, live_stream=live_stream, results_dir=tmp_path)

    assert not view.settings.enabled
    assert not view.power_button.isChecked()
    assert not view.hero_banner.banner_pixmap.isNull()
    assert view._sliders_opacity.opacity() < 1.0
    assert view._eq_opacity.opacity() < 1.0

    # Toggle ON via headphones area starts stream and saves active_enhancer.json.
    live_stream.active_input_name = "CABLE Output (VB-Audio Virtual)"
    live_stream.active_output_name = "Динамики (WALKER WBT-83)"
    view.power_button.click()
    assert view.settings.enabled is True
    assert live_stream.is_running is True
    assert live_stream.start_calls == 1
    assert view._sliders_opacity.opacity() == pytest.approx(1.0)
    assert "CABLE Output" in view.stream_status_label.text()
    assert "звук улучшается" not in view.stream_status_label.text().lower()
    assert view.headphones_label.text() == "WALKER WBT-83"
    assert not hasattr(view.hero_banner, "power_state_label")
    assert view.power_button.cursor().shape() == view.hero_banner.cursor().shape()

    # Moving sliders + EQ hot-updates stream without restarting it.
    view.clarity_slider.setValue(12)  # 6.0 (60%)
    view.dynamic_slider.setValue(9)  # 4.5 (45%)
    view.volume_slider.setValue(-6)  # -3.0 dB
    view.eq_widget.left_button.click()
    view.eq_widget.sliders[6000].setValue(10)  # +5.0 dB
    view.set_headphones_model("AirPods Pro")

    assert live_stream.start_calls == 1
    assert live_stream.stop_calls == 0
    assert view.settings.clarity == pytest.approx(6.0)
    assert view.settings.dynamic_boost == pytest.approx(4.5)
    assert view.settings.volume_db == pytest.approx(-3.0)
    assert view.settings.eq_left_db[6000] == pytest.approx(5.0)
    assert view.settings.headphones_model == "AirPods Pro"
    assert view.clarity_value_label.text() == "60%"
    assert view.dynamic_value_label.text() == "45%"
    assert view.volume_value_label.text() == "-3.0 дБ"

    saved_path = tmp_path / "active_enhancer.json"
    assert saved_path.exists()
    reloaded = SoundEnhancerSettings.load_json(saved_path)
    assert reloaded.clarity == pytest.approx(6.0)
    assert reloaded.dynamic_boost == pytest.approx(4.5)
    assert reloaded.volume_db == pytest.approx(-3.0)
    assert reloaded.eq_left_db[6000] == pytest.approx(5.0)
    assert reloaded.headphones_model == "AirPods Pro"

    # Reset clears EQ and all 3 sliders to 0 while keeping power state.
    view.reset_to_defaults()
    assert view.settings.enabled is True
    assert view.settings.clarity == 0.0
    assert view.settings.dynamic_boost == 0.0
    assert view.settings.volume_db == 0.0
    assert view.settings.eq_left_db[6000] == 0.0

    # Toggle OFF stops stream and persists enabled=False.
    view.power_button.click()
    assert view.settings.enabled is False
    assert live_stream.is_running is False
    assert live_stream.stop_calls == 1
    assert view.headphones_label.text() == "AirPods Pro"
    assert SoundEnhancerSettings.load_json(saved_path).enabled is False


def test_sound_control_vbcable_missing_fallback_and_corrupt_json(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    enhancer_path = tmp_path / "active_enhancer.json"
    enhancer_path.write_text("{broken json", encoding="utf-8")

    loaded, from_disk, warning = load_active_enhancer_settings(enhancer_path)
    assert from_disk is False
    assert warning is not None
    assert loaded.enabled is False

    backend = FakeAudioBackend()
    live_stream = FakeLiveStream(simulate_vbcable_missing=True)
    view = SoundControlView(repo, backend, live_stream=live_stream, results_dir=tmp_path)
    assert view.load_warning is not None
    assert "безопасные настройки" in view.stream_status_label.text().lower()

    view.power_button.click()
    assert live_stream.is_running is False
    assert live_stream.using_fallback is True
    assert "безопасный режим" in view.stream_status_label.text().lower()
    assert "vb-cable" in view.stream_status_label.text().lower()

    # Before/After preview inside DetailsView works even when VB-Cable is unavailable.
    details = DetailsView(repo, backend, lambda: view.settings)
    assert details.preview_bar.preview_combo.count() >= 4
    details.preview_bar.before_radio.setChecked(True)
    assert details.preview_bar.play(blocking=False) is True
    before_audio = backend.played[-1].audio

    view.eq_widget.left_button.click()
    view.eq_widget.sliders[4000].setValue(16)  # +8.0 dB L
    view.eq_widget.right_button.click()
    view.eq_widget.sliders[4000].setValue(-8)  # -4.0 dB R
    details.preview_bar.after_radio.setChecked(True)
    assert details.preview_bar.play(blocking=False) is True
    after_audio = backend.played[-1].audio
    assert after_audio.ndim == 2 and after_audio.shape[1] == 2
    assert not np.allclose(before_audio, after_audio)
    assert not np.allclose(after_audio[:, 0], after_audio[:, 1])
    assert float(np.max(np.abs(after_audio))) <= 1.0


def test_profile_summary_flat_asymmetric_and_measured_diff() -> None:
    flat_text = format_enhancer_summary(SoundEnhancerSettings())
    assert "ровный" in flat_text.lower()
    assert "5-этапную" in flat_text.lower()
    assert "безопасность громкости" in flat_text.lower()
    assert "тест ещё не проводился" in flat_text.lower()

    subtle_asym = SoundEnhancerSettings(
        eq_left_db={4000: 1.0}, eq_right_db={4000: 0.5}, volume_db=0.0
    )
    subtle_text = format_enhancer_summary(subtle_asym)
    assert "индивидуальные l/r" in subtle_text.lower()
    assert "щадящий уровень" in subtle_text.lower()

    measured = _sample_settings()
    exact_text = format_enhancer_summary(measured)
    assert "подъём высоких частот" in exact_text.lower()
    assert "асимметрия" in exact_text.lower()
    assert "точно совпадают" in exact_text.lower()

    loud_text = format_enhancer_summary(measured.model_copy(update={"volume_db": 8.0}))
    assert "высокий уровень" in loud_text.lower()

    tweaked = measured.model_copy(
        update={
            "clarity": 4.0,
            "volume_db": -1.0,
            "eq_left_db": {**measured.eq_left_db, 4000: 9.0},
        }
    )
    diff_text = format_enhancer_summary(tweaked)
    assert "ручные правки" in diff_text.lower()
    assert "EQ" in diff_text
    assert "Чёткость (6.5 → 4.0)" in diff_text
    assert "Громкость (+2.5 → -1.0 дБ)" in diff_text


def test_sound_control_autoload_valid_json_and_wizard_transfer(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    initial = _sample_settings()
    initial.save_json(tmp_path / "active_enhancer.json")

    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    window = MainWindow(
        repository=repo,
        audio_backend=backend,
        live_stream=live_stream,
        results_dir=tmp_path,
        start_view="sound_control",
    )

    assert window.stack.currentWidget() is window.sound_control_view
    assert not hasattr(window, "open_sound_control_button")
    assert not hasattr(window, "open_wizard_button")
    assert window.sound_control_view.loaded_from_disk is True
    assert window.sound_control_view.settings.clarity == pytest.approx(6.5)
    assert window.sound_control_view.eq_widget.gains()[0][6000] == pytest.approx(7.5)

    # Open DetailsView from SoundControlView and return via explicit Back button.
    window.sound_control_view.details_button.click()
    assert window.stack.currentWidget() is window.details_view
    window.details_view.headphones_combo.setCurrentText("Sony WH-1000XM5")
    assert window.sound_control_view.headphones_model() == "Sony WH-1000XM5"
    window.details_view.back_button.click()
    assert window.stack.currentWidget() is window.sound_control_view

    # Open minimalist 5-step auto wizard from SoundControlView -> resets to 0 & enables bypass.
    window.sound_control_view.wizard_button.click()
    assert window.stack.currentWidget() is window.wizard_view
    assert live_stream.is_bypassed is True
    assert window.wizard_view.settings.clarity == 0.0
    assert window.wizard_view.settings.volume_db == 0.0

    # Complete wizard via profile + auto-step signals to validate transfer back to SoundControl.
    window.wizard_view._on_profile_measured(_sample_profile())
    window.wizard_view._on_speech_tuning_skipped()
    window.wizard_view._on_clarity_completed(8.0)
    window.wizard_view._on_dynamic_completed(5.5)
    window.wizard_view._on_volume_completed(1.5)
    assert window.wizard_view.current_step() == 5
    window.wizard_view.done_step.apply_button.click()

    # Bypass disabled, returned directly to SoundControlView, live stream updated once.
    assert live_stream.is_bypassed is False
    assert len(live_stream.settings_history) == 1
    assert window.stack.currentWidget() is window.sound_control_view
    sc = window.sound_control_view
    assert sc.clarity_slider.value() == 16  # 8.0
    assert sc.dynamic_slider.value() == 11  # 5.5
    assert sc.volume_slider.value() == 3  # +1.5 dB
    assert sc.eq_widget.gains()[0][4000] == pytest.approx(6.0)
    assert sc.eq_widget.gains()[1][4000] == pytest.approx(3.5)
    assert sc.headphones_model() == "Sennheiser HD 600"
    assert window.details_view.headphones_combo.currentText() == "Sennheiser HD 600"

    # Reset button inside DetailsView zeros out EQ & sliders.
    sc.details_button.click()
    window.details_view.reset_button.click()
    assert sc.settings.clarity == 0.0
    assert sc.settings.eq_left_db[4000] == 0.0
    window.details_view.back_button.click()
    assert window.stack.currentWidget() is window.sound_control_view
    window.close()


def test_system_tray_hides_window_keeps_live_stream_and_quits_cleanly(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    window = MainWindow(
        repository=repo,
        audio_backend=backend,
        live_stream=live_stream,
        results_dir=tmp_path,
        start_view="sound_control",
        enable_tray=True,
    )
    assert window.tray_icon is not None
    assert window.tray_toggle_action is not None

    window.show()
    window.sound_control_view.power_button.click()
    assert live_stream.is_running is True
    assert window.tray_toggle_action.isChecked() is True

    # Closing window with tray enabled hides it and keeps live audio running.
    window.close()
    assert window.isVisible() is False
    assert live_stream.is_running is True
    assert live_stream.stop_calls == 0

    window.restore_from_tray()
    assert window.isVisible() is True

    # Applying wizard settings syncs tray & live stream cleanly and disables bypass.
    window.sound_control_view.power_button.click()
    assert live_stream.is_running is False
    assert window.tray_toggle_action.isChecked() is False
    window.sound_control_view.wizard_button.click()
    assert live_stream.is_bypassed is True
    window.wizard_view.done_step.apply_button.click()
    assert live_stream.is_bypassed is False
    assert live_stream.is_running is True
    assert window.tray_toggle_action.isChecked() is True

    # Explicit Quit stops live audio and marks _force_quit.
    window.quit_application()
    assert window._force_quit is True
    assert live_stream.is_running is False
    assert live_stream.stop_calls == 2


def test_single_active_enhancer_read_in_main_window_and_entry_point(
    qapp, repo: StimulusRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    import speechclarity.audio.live_stream as live_stream_mod

    main_mod = importlib.import_module("speechclarity.ui.main")

    sample = _sample_settings()
    enhancer_path = tmp_path / "active_enhancer.json"
    sample.save_json(enhancer_path)

    load_calls: list[Path] = []
    real_loader = main_mod.load_active_enhancer_settings

    def counting_loader(path: Path):
        load_calls.append(Path(path))
        return real_loader(path)

    monkeypatch.setattr(main_mod, "load_active_enhancer_settings", counting_loader)
    monkeypatch.setattr(
        "speechclarity.ui.sound_control_view.load_active_enhancer_settings",
        counting_loader,
    )

    # 1. Direct MainWindow instantiation reads active_enhancer.json exactly once.
    window = MainWindow(
        repository=repo,
        audio_backend=FakeAudioBackend(),
        live_stream=FakeLiveStream(),
        results_dir=tmp_path,
        start_view="sound_control",
    )
    assert len(load_calls) == 1
    assert window.sound_control_view.loaded_from_disk is True
    assert window.sound_control_view.load_warning is None
    assert window.sound_control_view.settings.clarity == pytest.approx(6.5)
    window.close()

    # 2. main() entry point also reads active_enhancer.json once and preserves warning.
    load_calls.clear()
    enhancer_path.write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(main_mod, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(main_mod, "DATASET_DIR", DATASET_DIR)
    created_windows: list[MainWindow] = []
    orig_main_window = main_mod.MainWindow

    def capture_window(*args, **kwargs):
        win = orig_main_window(*args, **kwargs)
        created_windows.append(win)
        return win

    monkeypatch.setattr(main_mod, "MainWindow", capture_window)
    monkeypatch.setattr(live_stream_mod, "SoundDeviceLiveStream", FakeLiveStream)
    monkeypatch.setattr(qapp, "exec", lambda: 0)

    rc = main_mod.main(["--minimized"])
    assert rc == 0
    assert len(load_calls) == 1
    assert len(created_windows) == 1
    win = created_windows[0]
    assert win.sound_control_view.loaded_from_disk is False
    assert win.sound_control_view.load_warning is not None
    assert "безопасные настройки" in win.sound_control_view.stream_status_label.text().lower()
    win.quit_application()
