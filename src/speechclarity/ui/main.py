"""Main window and GUI entry point for SpeechClarity."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.audio.sounddevice_backend import SoundDeviceBackend
from speechclarity.audio.volume import VolumeController
from speechclarity.audio.windows_audio import CoreAudioRouter, WindowsAudioRouter
from speechclarity.config import DATASET_DIR, RESULTS_DIR
from speechclarity.core.sound_profiles import has_active_profile
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.ui.autostart import is_autostart_enabled, set_autostart_enabled
from speechclarity.ui.call_mode_controller import CallModeController
from speechclarity.ui.details_view import DetailsView
from speechclarity.ui.enhancer_summary import load_active_enhancer_settings
from speechclarity.ui.exit_guard import confirm_safe_exit
from speechclarity.ui.first_run_wizard import FirstRunWizardDialog
from speechclarity.ui.smoke import run_smoke_cycle
from speechclarity.ui.sound_control_view import SoundControlView
from speechclarity.ui.stream_watchdog import StreamWatchdog
from speechclarity.ui.texts import APP_TITLE
from speechclarity.ui.theme import apply_cyan_theme
from speechclarity.ui.tray import TrayController, make_tray_icon
from speechclarity.ui.window_wiring import (
    connect_window_signals,
    emergency_restore_direct_output,
    refresh_audio_devices,
    run_cli,
    sync_details_view,
)
from speechclarity.ui.wizard_view import TuningWizardView

__all__ = ["MainWindow", "create_application", "main", "run_smoke_cycle"]


def _load_repository(dataset_dir: Path) -> tuple[StimulusRepository | None, str | None]:
    try:
        return StimulusRepository.from_dataset_dir(dataset_dir), None
    except Exception as exc:
        return None, (
            f"Не удалось загрузить аудиобазу ({dataset_dir}): {exc}. "
            "Проверка частот работает, но предпрослушивание «До / После» недоступно."
        )


class MainWindow(QMainWindow):
    """Top-level window hosting SoundControlView, TuningWizardView, and DetailsView."""

    def __init__(
        self,
        *,
        repository: StimulusRepository | None = None,
        audio_backend: AudioBackend | None = None,
        live_stream: LiveAudioStream | None = None,
        audio_router: WindowsAudioRouter | None = None,
        volume_controller: VolumeController | None = None,
        dataset_dir: Path = DATASET_DIR,
        results_dir: Path = RESULTS_DIR,
        enable_tray: bool = False,
        enable_hotkeys: bool = False,
        enable_watchdog: bool | None = None,
        initial_enhancer_state: tuple[SoundEnhancerSettings, bool, str | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_TITLE)
        self.resize(860, 620)
        self.audio_backend: AudioBackend = audio_backend or SoundDeviceBackend()
        self.live_stream, self.results_dir = live_stream, Path(results_dir)
        self.audio_router: WindowsAudioRouter = audio_router or CoreAudioRouter()
        self._enable_tray, self._force_quit = enable_tray, False
        self.tray: TrayController | None = None
        self._first_run_dialog: FirstRunWizardDialog | None = None
        if repository is None:
            repository, self.dataset_load_error = _load_repository(dataset_dir)
        else:
            self.dataset_load_error = None
        self.repository = repository

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.error_banner = QLabel(self.dataset_load_error or "")
        self.error_banner.setWordWrap(True)
        self.error_banner.setStyleSheet(
            "background-color: #7f1d1d; color: #fecaca; padding: 8px 14px;"
        )
        self.error_banner.setVisible(bool(self.dataset_load_error))
        layout.addWidget(self.error_banner)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)

        enhancer_state = initial_enhancer_state or load_active_enhancer_settings(
            self.results_dir / ACTIVE_ENHANCER_FILENAME
        )
        sc = SoundControlView(
            self.repository, self.audio_backend, live_stream=live_stream,
            results_dir=results_dir, initial_state=enhancer_state,
        )
        self.sound_control_view = sc
        self.wizard_view = TuningWizardView(
            self.repository,
            self.audio_backend,
            live_stream=live_stream,
            volume_controller=volume_controller,
            results_dir=results_dir,
        )
        self.details_view = DetailsView(self.repository, self.audio_backend, lambda: sc.settings)
        self.active_enhancer_settings: SoundEnhancerSettings = sc.settings
        self.call_controller = CallModeController(
            repository=self.repository, live_stream=live_stream,
            settings_provider=lambda: sc.settings, results_dir=results_dir,
            enable_hotkeys=enable_hotkeys, parent=self,
        )
        self.watchdog = StreamWatchdog(live_stream, lambda: sc.settings, parent=self)
        for view in (self.sound_control_view, self.wizard_view, self.details_view):
            self.stack.addWidget(view)

        connect_window_signals(self)
        refresh_audio_devices(self)
        self.details_view.set_autostart_checked(is_autostart_enabled())
        self.open_sound_control()
        self.sound_control_view.set_call_active(
            self.call_controller.is_active, self.call_controller.hotkey_label
        )
        self.setWindowIcon(make_tray_icon(self.active_enhancer_settings.enabled))
        if self._enable_tray:
            self.tray = TrayController(
                self,
                on_open=self.restore_from_tray,
                on_toggle_processing=self.sound_control_view.power_button.setChecked,
                on_toggle_call=lambda: self.call_controller.toggle_call(source="tray"),
                on_toggle_autostart=self._on_autostart_toggled,
                on_emergency_restore=lambda: emergency_restore_direct_output(self),
                on_quit=self.quit_application,
                autostart_enabled=is_autostart_enabled(),
                hotkey_label=self.call_controller.hotkey_label,
            )
            self._sync_tray_state()
        if (enable_watchdog if enable_watchdog is not None else live_stream is not None):
            self.watchdog.start()

    def _on_autostart_toggled(self, checked: bool) -> None:
        ok, _err = set_autostart_enabled(checked)
        actual = checked if ok else is_autostart_enabled()
        if self.tray is not None:
            self.tray.set_autostart_checked(actual)
        self.details_view.set_autostart_checked(actual)

    def _sync_tray_state(self) -> None:
        enabled = bool(self.active_enhancer_settings.enabled)
        self.sound_control_view.set_call_active(
            self.call_controller.is_active, self.call_controller.hotkey_label
        )
        icon = (
            self.tray.sync(
                enabled=enabled,
                call_active=self.call_controller.is_active,
                hotkey_label=self.call_controller.hotkey_label,
            )
            if self.tray is not None
            else make_tray_icon(enabled)
        )
        self.setWindowIcon(icon)

    def should_show_first_run(self) -> bool:
        """Return True on first launch when no active profile has been configured yet."""
        return not has_active_profile(
            self.sound_control_view.settings,
            self.sound_control_view.loaded_from_disk,
        )

    def open_first_run_wizard(self) -> FirstRunWizardDialog:
        """Open (or raise) the 3-step connection wizard."""
        if self._first_run_dialog is not None:
            self._first_run_dialog.close()
        dlg = FirstRunWizardDialog(
            audio_backend=self.audio_backend,
            live_stream=self.live_stream,
            audio_router=self.audio_router,
            repository=self.repository,
            settings_provider=lambda: self.sound_control_view.settings,
            on_ensure_stream=self.sound_control_view.ensure_live_stream_synced,
            parent=self,
        )
        dlg.completed.connect(self.sound_control_view.mark_onboarding_completed)
        dlg.output_device_selected.connect(
            lambda name, ha: self.details_view.output_device_changed.emit(name, ha)
        )
        dlg.headphones_selected.connect(self.sound_control_view.set_headphones_model)
        dlg.refresh_devices_requested.connect(lambda: refresh_audio_devices(self))
        self._first_run_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def quit_application(self, *, interactive: bool | None = None) -> None:
        preferred = self.sound_control_view.settings.output_device_name or getattr(
            self.live_stream, "active_output_name", None
        )
        if not confirm_safe_exit(self, self.audio_router, preferred, interactive=interactive):
            return
        self.watchdog.stop()
        self._force_quit = True
        self.close()
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.quit()

    def _on_call_hotkey_changed(self, label: str) -> None:
        self.call_controller.set_hotkey_preset(label)
        self._sync_tray_state()

    def _enable_processing(self) -> None:
        if not self.sound_control_view.power_button.isChecked():
            self.sound_control_view.power_button.setChecked(True)
        else:
            self.sound_control_view.ensure_live_stream_synced()
        self.call_controller.refresh_processing_state()

    def open_sound_control(self) -> None:
        self.wizard_view.stop_all()
        self.details_view.stop_preview()
        if self.live_stream is not None and self.live_stream.is_running:
            self.live_stream.set_bypass(not self.sound_control_view.settings.enabled)
            self.sound_control_view._refresh_stream_status()
        sync_details_view(self)
        self.stack.setCurrentWidget(self.sound_control_view)

    def open_details_view(self) -> None:
        self.wizard_view.stop_all()
        refresh_audio_devices(self)
        sync_details_view(self)
        self.details_view.set_autostart_checked(is_autostart_enabled())
        self.stack.setCurrentWidget(self.details_view)

    def open_tuning_wizard(self) -> None:
        self.call_controller.end_call(immediate=True, reason="wizard_opened")
        self.details_view.stop_preview()
        self.stack.setCurrentWidget(self.wizard_view)
        self.wizard_view.start_fresh_test(
            headphones_model=self.sound_control_view.headphones_model()
        )

    def _on_sound_control_changed(self, settings: SoundEnhancerSettings) -> None:
        was_enabled = self.active_enhancer_settings.enabled
        self.active_enhancer_settings = settings
        if was_enabled and not settings.enabled and self.call_controller.is_active:
            self.call_controller.end_call(immediate=True, reason="processing_disabled")
        else:
            self.call_controller.refresh_processing_state()
        self.call_controller.schedule_reference_refresh()
        sync_details_view(self)
        self.details_view.refresh_preview_if_active()
        self._sync_tray_state()

    def _on_enhancer_settings_applied(self, settings: SoundEnhancerSettings) -> None:
        self.active_enhancer_settings = settings
        self.sound_control_view.apply_tested_settings(settings, save=False, notify_stream=False)
        self.sound_control_view.ensure_live_stream_synced()
        self.call_controller.schedule_reference_refresh()
        self._sync_tray_state()
        self.open_sound_control()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._enable_tray and not self._force_quit and self.tray is not None:
            self.hide()
            event.ignore()
            self.tray.notify_minimized_once()
            return
        if not self._force_quit:
            preferred = self.sound_control_view.settings.output_device_name or getattr(
                self.live_stream, "active_output_name", None
            )
            if not confirm_safe_exit(self, self.audio_router, preferred):
                event.ignore()
                return
        self.watchdog.stop()
        if self._first_run_dialog is not None:
            self._first_run_dialog.close()
        self.call_controller.shutdown()
        self.wizard_view.stop_all()
        self.details_view.stop_preview()
        self.sound_control_view.stop_all()
        if self.tray is not None:
            self.tray.hide()
        super().closeEvent(event)


def create_application(argv: list[str] | None = None) -> QApplication:
    """Return an existing QApplication or create a new one with the Cyan theme."""
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication(argv if argv is not None else sys.argv)
    apply_cyan_theme(app)
    return app


def main(argv: list[str] | None = None) -> int:
    """Launch the SpeechClarity desktop GUI (or --smoke self-check)."""
    return run_cli(
        argv,
        MainWindow,
        create_application,
        results_dir=RESULTS_DIR,
        enhancer_loader=load_active_enhancer_settings,
    )


if __name__ == "__main__":
    raise SystemExit(main())
