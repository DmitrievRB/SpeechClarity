"""Signal wiring, device sync, emergency restore, and CLI launch helpers for MainWindow."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices

from speechclarity.audio.devices import clean_device_label, list_physical_output_devices
from speechclarity.audio.volume import create_default_volume_controller
from speechclarity.config import PROJECT_ROOT, RESULTS_DIR, migrate_legacy_results
from speechclarity.core.tone_math import build_profile_from_audiogram
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.ui.enhancer_summary import load_active_enhancer_settings
from speechclarity.ui.smoke import run_smoke_cycle

if TYPE_CHECKING:
    from speechclarity.ui.main import MainWindow


def connect_window_signals(window: MainWindow) -> None:
    """Connect SoundControlView, TuningWizardView, DetailsView, Watchdog, and CallModeController."""
    sc, dv, cc = window.sound_control_view, window.details_view, window.call_controller
    window.wizard_view.settings_applied.connect(window._on_enhancer_settings_applied)
    window.wizard_view.back_to_main_requested.connect(window.open_sound_control)
    sc.open_wizard_requested.connect(window.open_tuning_wizard)
    sc.open_setup_wizard_requested.connect(window.open_first_run_wizard)
    sc.open_details_requested.connect(window.open_details_view)
    sc.call_toggle_requested.connect(lambda: cc.toggle_call(source="button"))
    sc.settings_changed.connect(window._on_sound_control_changed)
    dv.back_requested.connect(window.open_sound_control)
    dv.open_setup_wizard_requested.connect(window.open_first_run_wizard)
    dv.headphones_changed.connect(sc.set_headphones_model)
    dv.output_device_changed.connect(
        lambda name, hostapi: _on_output_device_changed(window, name, hostapi)
    )
    dv.refresh_devices_requested.connect(lambda: refresh_audio_devices(window))
    dv.autostart_toggled.connect(window._on_autostart_toggled)
    dv.reset_requested.connect(sc.reset_to_defaults)
    dv.reset_call_learning_requested.connect(cc.reset_learning)
    dv.call_hotkey_changed.connect(window._on_call_hotkey_changed)
    dv.call_logging_toggled.connect(cc.set_diagnostics_logging_enabled)
    dv.call_auto_detect_toggled.connect(cc.set_auto_detect_calls)
    dv.add_watched_app_requested.connect(
        lambda proc, disp: cc.add_watched_app(proc, disp)
    )
    dv.remove_watched_app_requested.connect(cc.remove_watched_app)
    dv.watched_app_flow_changed.connect(
        lambda proc, flow: cc.set_watched_app_flow(proc, flow)  # type: ignore[arg-type]
    )
    dv.refresh_audio_apps_requested.connect(lambda: sync_details_view(window))
    dv.open_call_logs_requested.connect(lambda: open_call_logs_dir(cc.logs_dir))
    dv.audiogram_applied.connect(
        lambda left_hl, right_hl: _apply_audiogram(window, left_hl, right_hl)
    )
    cc.enable_processing_requested.connect(window._enable_processing)
    cc.profile_changed.connect(lambda _p: sync_details_view(window))
    cc.call_state_changed.connect(lambda _a: window._sync_tray_state())
    window.watchdog.status_changed.connect(lambda: _on_watchdog_status(window))
    window.watchdog.device_disconnected.connect(lambda name: _notify_disconnect(window, name))
    window.watchdog.device_reconnected.connect(lambda name: _notify_reconnect(window, name))


def _sync_backend_output_device(window: MainWindow) -> None:
    setter = getattr(window.audio_backend, "set_output_device", None)
    if not callable(setter):
        return
    sc = window.sound_control_view
    target = sc.settings.output_device_name or getattr(
        window.live_stream, "active_output_name", None
    )
    hostapi = sc.settings.output_hostapi or getattr(
        window.live_stream, "active_hostapi_name", None
    )
    setter(target, hostapi)


def refresh_audio_devices(window: MainWindow) -> None:
    """Refresh physical stereo output list in DetailsView and bind playback backend."""
    stream = window.live_stream
    if stream is not None:
        refresh_fn = getattr(stream, "refresh_devices", None)
        raw = refresh_fn() if callable(refresh_fn) else stream.list_output_devices()
        physical = list_physical_output_devices(raw)
    else:
        physical = []
    sc = window.sound_control_view
    window.details_view.set_output_devices(
        physical,
        sc.settings.output_device_name,
        sc.settings.output_hostapi,
    )
    _sync_backend_output_device(window)


def _apply_audiogram(
    window: MainWindow, left_hl: dict[int, float], right_hl: dict[int, float]
) -> None:
    sc = window.sound_control_view
    profile = build_profile_from_audiogram(
        left_hl, right_hl, headphones_model=sc.headphones_model()
    )
    computed = SoundEnhancerSettings.from_hearing_profile(profile, enabled=True)
    merged = sc.settings.model_copy(
        update={
            "enabled": True,
            "eq_left_db": dict(computed.eq_left_db),
            "eq_right_db": dict(computed.eq_right_db),
            "measured_eq_db": {
                "left": dict(computed.eq_left_db),
                "right": dict(computed.eq_right_db),
            },
            "onboarding_completed": True,
            "correction_strength_pct": 100,
            "scenario": "normal",
            "preset_id": None,
            "timestamp": computed.timestamp,
        }
    )
    sc.apply_tested_settings(merged, save=True, notify_stream=True)
    sc.ensure_live_stream_synced()
    window.details_view.audiogram_card.show_applied_status(
        "Профиль по аудиограмме применён (half-gain, 7 полос)."
    )


def _on_output_device_changed(
    window: MainWindow, name: str | None, hostapi: str | None
) -> None:
    window.sound_control_view.set_output_device(name, hostapi)
    _sync_backend_output_device(window)
    sync_details_view(window)


def _on_watchdog_status(window: MainWindow) -> None:
    window.sound_control_view._refresh_stream_status()
    _sync_backend_output_device(window)
    sync_details_view(window)


def _notify_disconnect(window: MainWindow, device_name: str) -> None:
    if window.tray is not None:
        window.tray.notify_device_disconnected(device_name)


def _notify_reconnect(window: MainWindow, device_name: str) -> None:
    if window.tray is not None:
        window.tray.notify_device_reconnected(device_name)


def emergency_restore_direct_output(window: MainWindow) -> bool:
    """Disable processing and switch Windows default playback back to physical headphones."""
    sc = window.sound_control_view
    if sc.power_button.isChecked():
        sc.power_button.setChecked(False)
    preferred = sc.settings.output_device_name or getattr(
        window.live_stream, "active_output_name", None
    )
    ok, restored_name = window.audio_router.restore_direct_output(preferred)
    if ok:
        if window.tray is not None:
            label = clean_device_label(restored_name or preferred or "Наушники")
            window.tray.notify_message(
                "Звук возвращён напрямую",
                f"Вывод Windows переключён на «{label}».",
            )
        return True
    window.audio_router.open_sound_settings()
    if window.tray is not None:
        window.tray.notify_message(
            "Откройте параметры звука",
            "Выберите ваши наушники в списке устройств вывода Windows.",
        )
    return False


def sync_details_view(window: MainWindow) -> None:
    """Mirror live stream status, headphones model, and call learning state into DetailsView."""
    text, color = window.sound_control_view.stream_status()
    window.details_view.set_stream_status(text, color)
    window.details_view.set_headphones_model(window.sound_control_view.headphones_model())
    prof = window.call_controller.profile
    window.details_view.set_call_level_status(
        window.call_controller.hotkey_label,
        window.call_controller.learning_status_text(),
        can_reset=(prof.learned_calls > 0 or bool(prof.history) or prof.bias_db != 0.0),
        logging_enabled=prof.diagnostics_logging_enabled,
        auto_detect_enabled=prof.auto_detect_calls,
        watched_apps=prof.watched_apps,
        available_audio_apps=window.call_controller.list_available_audio_apps(),
    )


def open_call_logs_dir(logs_dir: Path) -> None:
    """Ensure call logs directory exists and open it in Explorer."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir)))


def run_cli(
    argv: list[str] | None,
    window_cls,
    app_factory,
    *,
    results_dir: Path | None = None,
    enhancer_loader=None,
) -> int:
    """Handle --smoke / --minimized CLI flags and launch the desktop GUI."""
    args = sys.argv[1:] if argv is None else argv
    if "--smoke" in args:
        idx = args.index("--results-dir") if "--results-dir" in args else -1
        if idx >= 0 and idx + 1 < len(args):
            target = Path(args[idx + 1])
            saved = run_smoke_cycle(results_dir=target)
            print(f"Smoke OK: saved {len(saved)} files to {target}")
        else:
            with tempfile.TemporaryDirectory(prefix="speechclarity_smoke_") as tmp:
                saved = run_smoke_cycle(results_dir=Path(tmp))
                print(f"Smoke OK: saved {len(saved)} files to {tmp}")
        return 0

    from speechclarity.audio.live_stream import SoundDeviceLiveStream

    active_results_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    loader = load_active_enhancer_settings if enhancer_loader is None else enhancer_loader
    if bool(getattr(sys, "frozen", False)):
        migrate_legacy_results(PROJECT_ROOT / "results", active_results_dir)
    enhancer_state = loader(active_results_dir / ACTIVE_ENHANCER_FILENAME)
    app = app_factory(argv)
    app.setQuitOnLastWindowClosed(False)
    window = window_cls(
        live_stream=SoundDeviceLiveStream(settings=enhancer_state[0]),
        volume_controller=create_default_volume_controller(),
        enable_tray=True,
        enable_hotkeys=True,
        initial_enhancer_state=enhancer_state,
    )
    window.sound_control_view.ensure_live_stream_synced()
    refresh_audio_devices(window)
    window._sync_tray_state()
    if "--minimized" not in args:
        window.show()
        if window.should_show_first_run():
            window.open_first_run_wizard()
    return app.exec()
