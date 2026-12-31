"""Offscreen tests for Stage 19: output device selection, L/R check, watchdog, and exit guard."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets as qw

from speechclarity.audio.devices import StreamDeviceInfo
from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.fake_live_stream import FakeLiveStream
from speechclarity.audio.windows_audio import AudioEndpointInfo, FakeWindowsAudioRouter
from speechclarity.config import DATASET_DIR
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.ui.exit_guard import confirm_safe_exit
from speechclarity.ui.main import MainWindow, create_application
from speechclarity.ui.window_wiring import emergency_restore_direct_output


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def test_details_view_output_device_persistence_and_lr_check(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    devices = [
        StreamDeviceInfo(1, "Динамики (Realtek)", 0, 2, 48000.0, 0, "Windows WASAPI"),
        StreamDeviceInfo(2, "Наушники (Sony BT)", 0, 2, 44100.0, 0, "Windows WASAPI"),
    ]
    live_stream = FakeLiveStream(
        SoundEnhancerSettings(enabled=True),
        output_devices=devices,
    )
    backend = FakeAudioBackend()
    window = MainWindow(
        repository=repo,
        audio_backend=backend,
        live_stream=live_stream,
        results_dir=tmp_path,
    )
    window.sound_control_view.ensure_live_stream_synced()
    window.open_details_view()

    combo = window.details_view.output_device_combo
    assert combo.count() == 3  # Auto + 2 physical devices
    sony_idx = next(
        i for i in range(combo.count()) if "Sony BT" in combo.itemText(i)
    )
    combo.setCurrentIndex(sony_idx)

    saved = SoundEnhancerSettings.load_json(tmp_path / ACTIVE_ENHANCER_FILENAME)
    assert saved.output_device_name == "Наушники (Sony BT)"
    assert saved.output_hostapi == "Windows WASAPI"
    assert live_stream.active_output_name == "Наушники (Sony BT)"

    # "Проверить L / R" plays strictly left-only then strictly right-only audio.
    window.details_view.test_lr_button.click()
    assert len(backend.played) == 1
    lr_audio = backend.played[-1].audio
    assert lr_audio.ndim == 2 and lr_audio.shape[1] == 2
    half = lr_audio.shape[0] // 2
    first_left_rms = float(np.sqrt(np.mean(lr_audio[: half - 1000, 0] ** 2)))
    first_right_rms = float(np.sqrt(np.mean(lr_audio[: half - 1000, 1] ** 2)))
    second_left_rms = float(np.sqrt(np.mean(lr_audio[half + 1000 :, 0] ** 2)))
    second_right_rms = float(np.sqrt(np.mean(lr_audio[half + 1000 :, 1] ** 2)))
    assert first_left_rms > 0.01
    assert first_right_rms == pytest.approx(0.0, abs=1e-7)
    assert second_left_rms == pytest.approx(0.0, abs=1e-7)
    assert second_right_rms > 0.01
    window.close()


def test_stream_watchdog_bluetooth_disconnect_and_auto_reconnect(
    qapp, tmp_path: Path
) -> None:
    devices = [
        StreamDeviceInfo(2, "Наушники (Walker BT)", 0, 2, 48000.0, 0, "Windows WASAPI"),
    ]
    settings = SoundEnhancerSettings(
        enabled=False, output_device_name="Наушники (Walker BT)"
    )
    live_stream = FakeLiveStream(settings=settings, output_devices=devices)
    window = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=live_stream,
        results_dir=tmp_path,
        enable_tray=True,
        initial_enhancer_state=(settings, False, None),
    )
    window.sound_control_view.ensure_live_stream_synced()
    assert live_stream.is_running is True
    assert live_stream.is_bypassed is True

    disconnected: list[str] = []
    reconnected: list[str] = []
    window.watchdog.device_disconnected.connect(disconnected.append)
    window.watchdog.device_reconnected.connect(reconnected.append)

    # Simulate BT disconnect -> stream drops, status warns, single tray signal emitted.
    live_stream.simulate_output_missing = True
    window.watchdog.check_now()
    window.watchdog.check_now()
    assert live_stream.is_running is False
    assert live_stream.device_lost is True
    assert disconnected == ["Walker BT"]
    assert "отключено" in window.sound_control_view.stream_status_label.text().lower()

    # Simulate BT reconnect -> stream auto-restarts and preserves bypass (enabled=False).
    live_stream.simulate_output_missing = False
    window.watchdog.check_now()
    assert live_stream.is_running is True
    assert live_stream.is_bypassed is True
    assert live_stream.device_lost is False
    assert reconnected == ["Walker BT"]

    # After stop(), watchdog does not resurrect the stream.
    window.watchdog.stop()
    live_stream.stop()
    live_stream.device_lost = True
    window.watchdog.check_now()
    assert live_stream.is_running is False
    window.quit_application()


def test_exit_guard_and_emergency_tray_restore(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cable_ep = AudioEndpointInfo("id-cable", "CABLE Input (VB-Audio Virtual Cable)")
    bt_ep = AudioEndpointInfo("id-bt", "Наушники (Walker BT)")
    router = FakeWindowsAudioRouter(
        default_endpoint=cable_ep,
        endpoints=[cable_ep, bt_ep],
        allow_switch=True,
    )
    settings = SoundEnhancerSettings(enabled=True, output_device_name="Наушники (Walker BT)")
    live_stream = FakeLiveStream(
        settings=settings,
        output_devices=[
            StreamDeviceInfo(1, "Наушники (Walker BT)", 0, 2, 48000.0, 0, "Windows WASAPI")
        ],
    )
    window = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=live_stream,
        audio_router=router,
        results_dir=tmp_path,
        enable_tray=True,
        initial_enhancer_state=(settings, False, None),
    )
    window.sound_control_view.ensure_live_stream_synced()

    # 1. Emergency tray action disables processing and switches Windows default to BT.
    assert window.tray is not None
    assert window.tray.emergency_action is not None
    assert emergency_restore_direct_output(window) is True
    assert window.sound_control_view.settings.enabled is False
    assert live_stream.is_bypassed is True
    assert router.default_endpoint == bt_ep

    # 2. When default is already physical, confirm_safe_exit allows exit without dialog.
    assert confirm_safe_exit(window, router, "Наушники (Walker BT)", interactive=True) is True

    # 3. When CABLE Input is default, "Открыть параметры звука" opens settings & cancels quit.
    router.default_endpoint = cable_ep

    def _mock_exec_open_settings(box: qw.QMessageBox) -> int:
        btn = next(b for b in box.buttons() if "параметры звука" in b.text().lower())
        box._clicked = btn  # type: ignore[attr-defined]
        return 0

    monkeypatch.setattr(qw.QMessageBox, "exec", _mock_exec_open_settings)
    monkeypatch.setattr(
        qw.QMessageBox,
        "clickedButton",
        lambda self: getattr(self, "_clicked", None),
    )
    assert confirm_safe_exit(window, router, "Наушники (Walker BT)", interactive=True) is False
    assert router.open_settings_calls == 1

    # 4. Dialog "Вернуть звук и выйти" switches default back to BT and allows quit.
    def _mock_exec_restore(box: qw.QMessageBox) -> int:
        btn = next(b for b in box.buttons() if "вернуть звук" in b.text().lower())
        box._clicked = btn  # type: ignore[attr-defined]
        return 0

    monkeypatch.setattr(qw.QMessageBox, "exec", _mock_exec_restore)
    assert confirm_safe_exit(window, router, "Наушники (Walker BT)", interactive=True) is True
    assert router.default_endpoint == bt_ep
    window.quit_application()
