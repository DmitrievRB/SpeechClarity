"""Offscreen tests for Stage 20: First-run wizard, main UX, strength, scenarios, presets."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent

from speechclarity.audio.devices import StreamDeviceInfo
from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.fake_live_stream import FakeLiveStream
from speechclarity.audio.windows_audio import AudioEndpointInfo, FakeWindowsAudioRouter
from speechclarity.config import DATASET_DIR, DEFAULT_BANDS_HZ
from speechclarity.core.sound_profiles import QUICK_PRESETS, SCENARIOS, apply_profile_controls
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.ui.main import MainWindow, create_application
from speechclarity.ui.theme import BG_CARD, TEXT_MUTED


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _measured_settings() -> SoundEnhancerSettings:
    left = {500: -1.0, 1000: 0.0, 2000: 2.0, 3000: 4.0, 4000: 6.0, 6000: 8.0}
    right = {500: 0.0, 1000: 0.0, 2000: 1.0, 3000: 2.0, 4000: 4.0, 6000: 4.0}
    return SoundEnhancerSettings(
        enabled=True,
        eq_left_db=dict(left),
        eq_right_db=dict(right),
        clarity=5.0,
        dynamic_boost=4.0,
        volume_db=1.5,
        headphones_model="Test Headphones",
        onboarding_completed=True,
        measured_eq_db={"left": dict(left), "right": dict(right)},
        measured_clarity=5.0,
        measured_dynamic_boost=4.0,
        measured_volume_db=1.5,
    )


def test_sound_profiles_strength_scaling_and_scenarios() -> None:
    base = _measured_settings()
    zero = apply_profile_controls(base, strength_pct=0)
    assert all(zero.eq_left_db[b] == 0.0 for b in DEFAULT_BANDS_HZ)
    assert zero.clarity == 0.0
    assert zero.dynamic_boost == 0.0
    assert zero.volume_db == pytest.approx(1.5)  # Volume is never multiplied by strength.

    half = apply_profile_controls(base, strength_pct=50)
    assert half.eq_left_db[4000] == pytest.approx(3.0)
    assert half.eq_right_db[4000] == pytest.approx(2.0)
    assert half.clarity == pytest.approx(2.5)
    assert half.dynamic_boost == pytest.approx(2.0)

    boost = apply_profile_controls(base, strength_pct=150)
    assert boost.eq_left_db[6000] == pytest.approx(12.0)  # Clamped at +12 dB
    assert boost.clarity == pytest.approx(7.5)

    calls = apply_profile_controls(base, strength_pct=100, scenario="calls")
    assert calls.eq_left_db[3000] == pytest.approx(6.0)  # 4.0 + 2.0
    assert calls.clarity == pytest.approx(6.5)

    restored = apply_profile_controls(calls, strength_pct=100, scenario="normal")
    assert restored.eq_left_db == base.eq_left_db
    assert restored.clarity == pytest.approx(base.clarity)


def test_first_run_wizard_3_steps_and_reopen(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    cable_ep = AudioEndpointInfo("id-cable", "CABLE Input (VB-Audio Virtual Cable)")
    bt_ep = AudioEndpointInfo("id-bt", "Наушники (Sony WH-1000XM5)")
    router = FakeWindowsAudioRouter(default_endpoint=cable_ep, endpoints=[cable_ep, bt_ep])
    devices = [
        StreamDeviceInfo(1, "Наушники (Sony WH-1000XM5)", 0, 2, 48000.0, 0, "Windows WASAPI"),
    ]
    live_stream = FakeLiveStream(output_devices=devices)
    backend = FakeAudioBackend()

    window = MainWindow(
        repository=repo,
        audio_backend=backend,
        live_stream=live_stream,
        audio_router=router,
        results_dir=tmp_path,
    )
    assert window.should_show_first_run() is True

    dlg = window.open_first_run_wizard()
    assert dlg.current_step() == 0
    assert dlg.check_vbcable() is True
    assert "уже идёт в vb-cable" in dlg.vbcable_status_label.text().lower()

    dlg.open_sound_settings_button.click()
    assert router.open_settings_calls == 1

    # Missing VB-Cable yields clear warning.
    live_stream.simulate_vbcable_missing = True
    assert dlg.check_vbcable() is False
    assert "не обнаружен" in dlg.vbcable_status_label.text().lower()
    live_stream.simulate_vbcable_missing = False

    # Step 2: headphones selection and L/R check.
    dlg.next_step1_button.click()
    assert dlg.current_step() == 1
    idx = next(
        i for i in range(dlg.output_device_combo.count())
        if "Sony" in dlg.output_device_combo.itemText(i)
    )
    dlg.output_device_combo.setCurrentIndex(idx)
    assert window.sound_control_view.settings.output_device_name == "Наушники (Sony WH-1000XM5)"
    dlg.test_lr_button.click()
    assert len(backend.played) == 1
    assert backend.played[-1].audio.shape[1] == 2

    # Step 3: live signal check detects incoming audio energy.
    dlg.next_step2_button.click()
    assert dlg.current_step() == 2
    assert live_stream.is_running is True
    live_stream.inject_feature(0.05, 0.03, 0.05, 0.25, 0.05)
    dlg._poll_live_signal()
    assert dlg._signal_detected is True
    assert dlg.signal_meter_bar.value() > 0

    dlg.finish_button.click()
    saved = SoundEnhancerSettings.load_json(tmp_path / ACTIVE_ENHANCER_FILENAME)
    assert saved.onboarding_completed is True
    assert window.should_show_first_run() is False

    # Can be reopened from both main screen and DetailsView.
    dlg2 = window.open_first_run_wizard()
    assert dlg2.current_step() == 0
    dlg2.close()
    window.close()


def test_sound_control_explicit_power_hold_ab_call_strength_presets_and_collapse(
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
    sc = window.sound_control_view
    sc.ensure_live_stream_synced()

    # Fine-tuning block is collapsed by default.
    assert sc.fine_tuning_toggle.isChecked() is False
    assert sc.fine_tuning_container.isVisible() is False

    # Expanding fine-tuning reveals sliders & L/R EQ; collapsing hides again.
    sc.fine_tuning_toggle.click()
    assert sc.fine_tuning_toggle.isChecked() is True
    sc.fine_tuning_toggle.click()
    assert sc.fine_tuning_toggle.isChecked() is False

    # Quick-start presets work without taking the hearing test.
    assert len(sc.preset_buttons) == len(QUICK_PRESETS) == 3
    sc.preset_buttons["bright_highs"].click()
    assert sc.settings.enabled is True
    assert sc.settings.preset_id == "bright_highs"
    assert sc.settings.eq_left_db[6000] == pytest.approx(7.0)
    assert live_stream.is_bypassed is False

    # Hold-original A/B via button press/release temporarily bypasses without saving enabled=False.
    sc.hold_original_button.pressed.emit()
    assert sc.is_hold_bypass_active is True
    assert live_stream.is_bypassed is True
    assert sc.settings.enabled is True
    assert SoundEnhancerSettings.load_json(tmp_path / ACTIVE_ENHANCER_FILENAME).enabled is True
    sc.hold_original_button.released.emit()
    assert sc.is_hold_bypass_active is False
    assert live_stream.is_bypassed is False

    # Hold-original A/B via F8 hotkey works identically.
    press_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_F8, Qt.KeyboardModifier.NoModifier)
    rel_ev = QKeyEvent(QKeyEvent.Type.KeyRelease, Qt.Key.Key_F8, Qt.KeyboardModifier.NoModifier)
    sc.keyPressEvent(press_ev)
    assert live_stream.is_bypassed is True
    sc.keyReleaseEvent(rel_ev)
    assert live_stream.is_bypassed is False

    # Strength slider scales active preset (0% -> 0, 150% -> scaled up).
    sc.strength_slider.setValue(50)
    assert sc.strength_value_label.text() == "50%"
    assert sc.settings.eq_left_db[6000] == pytest.approx(3.5)

    # Scenarios switch cleanly.
    assert len(sc.scenario_buttons) == len(SCENARIOS) == 4
    sc.scenario_buttons["calls"].click()
    assert sc.settings.scenario == "calls"

    # Visible Call button toggles CallModeController.
    assert sc.call_button.isChecked() is False
    sc.call_button.click()
    assert window.call_controller.is_active is True
    assert sc.call_button.isChecked() is True
    assert "активен" in sc.call_button.text().lower()
    sc.call_button.click()
    assert window.call_controller.is_active is False
    assert sc.call_button.isChecked() is False

    # Explicit power button and hero headphones click stay synchronized.
    sc.power_button.click()
    assert sc.settings.enabled is False
    assert live_stream.is_bypassed is True
    sc.hero_banner.power_button.click()
    assert sc.settings.enabled is True
    assert live_stream.is_bypassed is False

    # No technical bypass jargon on main status & high-contrast muted text (#cbd5e1 on #0f172a).
    status_low = sc.stream_status_label.text().lower()
    assert "bypass" not in status_low
    assert "pass-through" not in status_low
    assert TEXT_MUTED.lower() == "#cbd5e1"
    assert BG_CARD.lower() == "#0f172a"
    window.close()


def test_run_cli_auto_opens_first_run_only_when_needed(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import speechclarity.audio.live_stream as live_stream_mod
    from speechclarity.ui import window_wiring
    from speechclarity.ui.enhancer_summary import load_active_enhancer_settings
    from speechclarity.ui.main import MainWindow

    opened_dialogs: list[bool] = []
    created_windows: list[MainWindow] = []
    orig_open = MainWindow.open_first_run_wizard
    orig_init = MainWindow.__init__

    def spy_open(self):
        opened_dialogs.append(True)
        return orig_open(self)

    def spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created_windows.append(self)

    monkeypatch.setattr(MainWindow, "open_first_run_wizard", spy_open)
    monkeypatch.setattr(MainWindow, "__init__", spy_init)
    monkeypatch.setattr(live_stream_mod, "SoundDeviceLiveStream", FakeLiveStream)
    monkeypatch.setattr(qapp, "exec", lambda: 0)

    # 1. Fresh results_dir -> opens first-run wizard automatically.
    rc = window_wiring.run_cli(
        [],
        MainWindow,
        create_application,
        results_dir=tmp_path,
        enhancer_loader=load_active_enhancer_settings,
    )
    assert rc == 0
    assert len(opened_dialogs) == 1

    # 2. Existing onboarded profile -> does not reopen wizard automatically.
    opened_dialogs.clear()
    _measured_settings().save_json(tmp_path / ACTIVE_ENHANCER_FILENAME)
    rc2 = window_wiring.run_cli(
        [],
        MainWindow,
        create_application,
        results_dir=tmp_path,
        enhancer_loader=load_active_enhancer_settings,
    )
    assert rc2 == 0
    assert opened_dialogs == []
    for win in created_windows:
        win.quit_application(interactive=False)
