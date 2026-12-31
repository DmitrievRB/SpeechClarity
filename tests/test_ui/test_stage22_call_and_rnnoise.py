"""Offscreen Stage 22 tests: Live Captions, WASAPI call detection, RNNoise UI, and spec."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from speechclarity.audio.call_detector import (
    FakeCallSessionProvider,
    WasapiSessionInfo,
    WindowsCallSessionProvider,
    detect_active_call,
)
from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.fake_live_stream import FakeLiveStream
from speechclarity.config import PROJECT_ROOT
from speechclarity.domain.call_level import (
    CALL_AUTO_LEVEL_FILENAME,
    CallAutoLevelProfile,
    WatchedCallApp,
)
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.dsp.enhancer import EnhancerProcessor
from speechclarity.dsp.rnnoise import RNNOISE_FRAME_SIZE
from speechclarity.ui.call_mode_controller import CallModeController
from speechclarity.ui.live_captions import trigger_windows_live_captions
from speechclarity.ui.main import MainWindow, create_application


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


class _DummyRnnoiseBackend:
    name = "dummy-rnnoise"

    def process_frame(self, frame_pcm_f32: np.ndarray) -> tuple[np.ndarray, float]:
        assert frame_pcm_f32.shape == (RNNOISE_FRAME_SIZE,)
        return frame_pcm_f32, 0.9

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_live_captions_button_and_noop_guard(qapp, tmp_path: Path) -> None:
    # Safe no-op in pytest/offscreen without injected sender.
    assert trigger_windows_live_captions() is False

    launched: list[bool] = []
    settings = SoundEnhancerSettings(enabled=True)
    controller = CallModeController(
        repository=None,
        live_stream=FakeLiveStream(settings=settings),
        settings_provider=lambda: settings,
        results_dir=tmp_path,
        enable_hotkeys=False,
        captions_launcher=lambda: launched.append(True) or True,
    )
    controller.start_call()
    controller.overlay.captions_button.click()
    assert launched == [True]
    controller.shutdown()


def test_wasapi_call_detector_rules_and_noop() -> None:
    provider = WindowsCallSessionProvider()
    assert provider.list_active_sessions() == []
    assert provider.list_audio_processes() == []

    # Empty watched_apps must never trigger call mode.
    assert (
        detect_active_call(
            [WasapiSessionInfo(pid=101, process_name="chrome.exe", flow="capture", active=True)],
            [],
        )
        is None
    )

    watched = [
        WatchedCallApp(process_name="max.exe", display_name="MAX", trigger_flow="capture"),
        WatchedCallApp(
            process_name="C:/Apps/Mango/mango-talker.exe",
            display_name="Mango Office",
            trigger_flow="any",
        ),
        WatchedCallApp(process_name="chrome.exe", display_name="Chrome", trigger_flow="capture"),
    ]
    assert watched[1].process_name == "mango-talker.exe"

    # Unwatched app is ignored even with active capture.
    assert (
        detect_active_call(
            [WasapiSessionInfo(pid=99, process_name="zoom.exe", flow="capture", active=True)],
            watched,
        )
        is None
    )

    # capture-only app ignores render-only playback (e.g. YouTube / voice message).
    assert (
        detect_active_call(
            [
                WasapiSessionInfo(pid=101, process_name="chrome.exe", flow="render", active=True),
                WasapiSessionInfo(pid=102, process_name="MAX.exe", flow="render", active=True),
            ],
            watched,
        )
        is None
    )

    # capture-only app triggers when microphone is active.
    max_call = detect_active_call(
        [
            WasapiSessionInfo(pid=102, process_name="MAX.exe", flow="render", active=True),
            WasapiSessionInfo(pid=102, process_name="MAX.exe", flow="capture", active=True),
        ],
        watched,
    )
    assert max_call is not None
    assert max_call.app_name == "MAX"
    assert max_call.process_name == "max.exe"
    assert max_call.flow == "capture"

    # trigger_flow="any" matches render, prefers capture, and ignores own PID / inactive.
    render_call = detect_active_call(
        [
            WasapiSessionInfo(
                pid=os.getpid(), process_name="mango-talker.exe", flow="capture", active=True
            ),
            WasapiSessionInfo(
                pid=222, process_name="mango-talker.exe", flow="render", active=False
            ),
            WasapiSessionInfo(
                pid=333, process_name="Mango-Talker.exe", flow="render", active=True
            ),
        ],
        watched,
    )
    assert render_call is not None
    assert render_call.app_name == "Mango Office"
    assert render_call.pid == 333
    assert render_call.flow == "render"

    capture_preferred = detect_active_call(
        [
            WasapiSessionInfo(
                pid=333, process_name="Mango-Talker.exe", flow="render", active=True
            ),
            WasapiSessionInfo(
                pid=334, process_name="Mango-Talker.exe", flow="capture", active=True
            ),
        ],
        watched,
    )
    assert capture_preferred is not None
    assert capture_preferred.pid == 334
    assert capture_preferred.flow == "capture"


def test_controller_auto_detect_debounce_suppress_and_details_toggle(
    qapp, tmp_path: Path
) -> None:
    settings = SoundEnhancerSettings(enabled=True)
    stream = FakeLiveStream(settings=settings)
    stream.start()
    provider = FakeCallSessionProvider()

    controller = CallModeController(
        repository=None,
        live_stream=stream,
        settings_provider=lambda: settings,
        results_dir=tmp_path,
        enable_hotkeys=False,
        session_provider=provider,
        auto_detect_confirm_polls=2,
    )

    # Timer stays stopped while watched_apps is empty.
    assert controller._detect_timer.isActive() is False

    assert controller.add_watched_app("mango-talker.exe", "Mango Office", "any") is True
    assert controller.add_watched_app("MANGO-TALKER.EXE", "Dup", "capture") is False
    assert controller.add_watched_app("max.exe", "MAX", "capture") is True
    assert controller._detect_timer.isActive() is True

    # First poll starts debounce, second poll activates call with detected_app.
    provider.sessions = [
        WasapiSessionInfo(pid=500, process_name="mango-talker.exe", flow="render", active=True)
    ]
    controller.poll_call_detection()
    assert controller.is_active is False
    controller.poll_call_detection()
    assert controller.is_active is True
    assert "Приложение: Mango Office" in controller.overlay.toolTip()

    # Manual close suppresses auto-reopen until session disappears.
    controller.overlay.close_button.click()
    assert controller.is_active is False
    controller.poll_call_detection()
    controller.poll_call_detection()
    assert controller.is_active is False

    # Session disappears -> suppression resets -> MAX capture call auto-starts and auto-ends.
    provider.sessions = []
    controller.poll_call_detection()
    provider.sessions = [
        WasapiSessionInfo(pid=600, process_name="max.exe", flow="capture", active=True)
    ]
    controller.poll_call_detection()
    controller.poll_call_detection()
    assert controller.is_active is True
    assert "Приложение: MAX" in controller.overlay.toolTip()

    # Removing the active auto-detected app ends call mode.
    assert controller.remove_watched_app("max.exe") is True
    assert controller.is_active is False

    # Re-add MAX and test normal auto-end debounce.
    assert controller.add_watched_app("max.exe", "MAX", "capture") is True
    controller.poll_call_detection()
    controller.poll_call_detection()
    assert controller.is_active is True
    provider.sessions = []
    controller.poll_call_detection()
    assert controller.is_active is True  # Needs 2 inactive polls to avoid flicker.
    controller.poll_call_detection()
    assert controller.is_active is False

    # Manual call must NEVER be auto-ended when WASAPI sessions are empty.
    controller.start_call(source="manual")
    controller.poll_call_detection()
    controller.poll_call_detection()
    assert controller.is_active is True
    controller.shutdown()

    # Legacy JSON without watched_apps loads cleanly with empty list.
    legacy_path = tmp_path / "legacy_call.json"
    legacy_path.write_text('{"schema_version": 1, "auto_detect_calls": true}', encoding="utf-8")
    legacy_prof = CallAutoLevelProfile.model_validate_json(legacy_path.read_text(encoding="utf-8"))
    assert legacy_prof.watched_apps == []

    # DetailsView UI add/flow-change/remove/toggle persists in call_auto_level.json.
    window = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=stream,
        results_dir=tmp_path,
        enable_hotkeys=False,
        initial_enhancer_state=(settings, True, None),
    )
    window.open_details_view()
    assert window.details_view.auto_detect_checkbox.isChecked() is True
    window.details_view.watched_apps_widget.add_app_requested.emit("telemost.exe", "Телемост")
    window.details_view.watched_apps_widget.flow_changed.emit("telemost.exe", "any")
    reloaded = CallAutoLevelProfile.model_validate_json(
        (tmp_path / CALL_AUTO_LEVEL_FILENAME).read_text(encoding="utf-8")
    )
    by_name = {a.process_name: a for a in reloaded.watched_apps}
    assert "telemost.exe" in by_name
    assert by_name["telemost.exe"].trigger_flow == "any"

    window.details_view.watched_apps_widget.remove_app_requested.emit("telemost.exe")
    window.details_view.auto_detect_checkbox.setChecked(False)
    reloaded2 = CallAutoLevelProfile.model_validate_json(
        (tmp_path / CALL_AUTO_LEVEL_FILENAME).read_text(encoding="utf-8")
    )
    assert reloaded2.auto_detect_calls is False
    assert all(a.process_name != "telemost.exe" for a in reloaded2.watched_apps)
    window.quit_application()


def test_honest_rnnoise_toggle_in_sound_control_view(qapp, tmp_path: Path) -> None:
    # Case 1: RNNoise unavailable -> toggle disabled and honestly explains fallback.
    unavailable_settings = SoundEnhancerSettings(enabled=True, rnnoise_enabled=True)
    stream_unavail = FakeLiveStream(settings=unavailable_settings)
    stream_unavail.processor = EnhancerProcessor(
        settings=unavailable_settings,
        sample_rate_hz=48000,
        rnnoise_factory=lambda: None,
    )
    win1 = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=stream_unavail,
        results_dir=tmp_path / "unavail",
        enable_hotkeys=False,
        initial_enhancer_state=(unavailable_settings, True, None),
    )
    sc1 = win1.sound_control_view
    assert sc1.rnnoise_checkbox.isEnabled() is False
    assert sc1.rnnoise_checkbox.isChecked() is False
    assert "не найдена" in sc1.rnnoise_status_label.text().lower()
    win1.quit_application()

    # Case 2: RNNoise available -> toggle enabled, updates settings & persists active_enhancer.json.
    avail_settings = SoundEnhancerSettings(enabled=True, rnnoise_enabled=False)
    stream_avail = FakeLiveStream(settings=avail_settings)
    stream_avail.processor = EnhancerProcessor(
        settings=avail_settings,
        sample_rate_hz=48000,
        rnnoise_factory=_DummyRnnoiseBackend,
    )
    avail_dir = tmp_path / "avail"
    win2 = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=stream_avail,
        results_dir=avail_dir,
        enable_hotkeys=False,
        initial_enhancer_state=(avail_settings, True, None),
    )
    sc2 = win2.sound_control_view
    assert sc2.rnnoise_checkbox.isEnabled() is True
    assert sc2.rnnoise_checkbox.isChecked() is False
    sc2.rnnoise_checkbox.setChecked(True)
    assert sc2.settings.rnnoise_enabled is True
    assert "активен" in sc2.rnnoise_status_label.text().lower()
    saved = SoundEnhancerSettings.load_json(avail_dir / ACTIVE_ENHANCER_FILENAME)
    assert saved.rnnoise_enabled is True
    win2.quit_application()


def test_spec_excludes_unused_qt_modules() -> None:
    spec_text = (PROJECT_ROOT / "SpeechClarity.spec").read_text(encoding="utf-8")
    for mod in (
        "PySide6.QtWebEngineCore",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtOpenGL",
        "PySide6.QtNetwork",
        "PySide6.QtPdf",
        "PySide6.QtMultimedia",
        "pyqtgraph",
        "opengl32sw.dll",
    ):
        assert mod in spec_text


def test_watched_app_subfolder_matching_and_visible_delete_button(qapp, tmp_path: Path) -> None:
    max_app = WatchedCallApp(
        process_name=r"C:\Users\me\AppData\Roaming\MAX\max.exe",
        display_name="MAX",
        trigger_flow="capture",
    )
    assert max_app.process_name == "max.exe"
    assert max_app.app_dir == r"c:\users\me\appdata\roaming\max"

    # Generic system directories must not be derived as app_dir.
    sys_app = WatchedCallApp(
        process_name=r"C:\Windows\System32\foo.exe",
        display_name="Foo",
        trigger_flow="capture",
    )
    assert sys_app.app_dir is None

    # Helper process inside MAX subfolder matches; unrelated process outside does not.
    matched = detect_active_call(
        [
            WasapiSessionInfo(
                pid=901,
                process_name="other.exe",
                flow="capture",
                active=True,
                process_path=r"C:\Apps\Other\other.exe",
            ),
            WasapiSessionInfo(
                pid=902,
                process_name="max-service.exe",
                flow="capture",
                active=True,
                process_path=r"C:\Users\me\AppData\Roaming\MAX\max-service\max-service.exe",
            ),
        ],
        [max_app, sys_app],
    )
    assert matched is not None
    assert matched.app_name == "MAX"
    assert matched.pid == 902

    # UI row has a visible "Удалить" button that removes the app.
    settings = SoundEnhancerSettings(enabled=True)
    stream = FakeLiveStream(settings=settings)
    win = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=stream,
        results_dir=tmp_path,
        enable_hotkeys=False,
        initial_enhancer_state=(settings, True, None),
    )
    win.open_details_view()
    widget = win.details_view.watched_apps_widget
    widget.add_app_requested.emit(r"C:\Users\me\AppData\Roaming\MAX\max.exe", "MAX")
    assert len(win.call_controller.profile.watched_apps) == 1
    row_buttons = [
        btn
        for btn in widget._rows_container.findChildren(type(widget.browse_exe_button))
        if btn.text() == "Удалить"
    ]
    assert len(row_buttons) == 1
    row_buttons[0].click()
    assert win.call_controller.profile.watched_apps == []
    win.quit_application()
