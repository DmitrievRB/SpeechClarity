"""Main window and GUI entry point for SpeechClarity."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QPainter,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QMenu,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.audio.sounddevice_backend import SoundDeviceBackend
from speechclarity.config import DATASET_DIR, RESULTS_DIR
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.call_level import CALL_AUTO_LEVEL_FILENAME
from speechclarity.domain.models import (
    ACTIVE_ENHANCER_FILENAME,
    HearingProfile,
    SessionSettings,
    SoundEnhancerSettings,
)
from speechclarity.ui.autostart import is_autostart_enabled, set_autostart_enabled
from speechclarity.ui.calibration_view import CalibrationView
from speechclarity.ui.call_mode_controller import CallModeController
from speechclarity.ui.details_view import DetailsView
from speechclarity.ui.enhancer_summary import load_active_enhancer_settings
from speechclarity.ui.report_view import ReportView
from speechclarity.ui.sound_control_view import SoundControlView
from speechclarity.ui.test_view import TestView
from speechclarity.ui.texts import APP_TITLE
from speechclarity.ui.theme import CYAN_STRONG, apply_cyan_theme
from speechclarity.ui.wizard_view import TuningWizardView

StartViewMode = Literal["calibration", "sound_control"]


def _make_tray_icon(enabled: bool) -> QIcon:
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor(CYAN_STRONG if enabled else "#475569"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(1, 1, 30, 30)
    painter.setPen(QColor("#ffffff" if not enabled else "#083344"))
    font = QFont("Segoe UI", 10)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "SC")
    painter.end()
    return QIcon(pixmap)


class MainWindow(QMainWindow):
    """Top-level window hosting FXSound-style Sound Control, Wizard, and legacy flow."""

    def __init__(
        self,
        *,
        repository: StimulusRepository | None = None,
        audio_backend: AudioBackend | None = None,
        live_stream: LiveAudioStream | None = None,
        dataset_dir: Path = DATASET_DIR,
        results_dir: Path = RESULTS_DIR,
        start_view: StartViewMode = "calibration",
        enable_tray: bool = False,
        enable_hotkeys: bool = False,
        initial_enhancer_state: tuple[SoundEnhancerSettings, bool, str | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_TITLE)
        self.resize(860, 620)

        self.audio_backend: AudioBackend = audio_backend or SoundDeviceBackend()
        self.live_stream = live_stream
        self.results_dir = Path(results_dir)
        self.dataset_load_error: str | None = None
        self.last_profile: HearingProfile | None = None
        self._has_unapplied_profile = False
        self._return_step_index = 4 if start_view == "sound_control" else 0
        self._enable_tray = enable_tray
        self._force_quit = False
        self._tray_notified = False
        self.tray_icon: QSystemTrayIcon | None = None
        self.tray_toggle_action: QAction | None = None
        self.tray_call_action: QAction | None = None
        self.tray_autostart_action: QAction | None = None

        if repository is None:
            try:
                repository = StimulusRepository.from_dataset_dir(dataset_dir)
            except Exception as exc:
                self.dataset_load_error = (
                    f"Не удалось загрузить аудиобазу ({dataset_dir}): {exc}. "
                    "Режим проверки частот работает, но плеер «До / После» недоступен."
                )
        self.repository = repository

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.error_banner = QLabel()
        self.error_banner.setWordWrap(True)
        self.error_banner.setStyleSheet(
            "background-color: #7f1d1d; color: #fecaca; padding: 8px 14px;"
        )
        self.error_banner.setText(self.dataset_load_error or "")
        self.error_banner.setVisible(bool(self.dataset_load_error))
        layout.addWidget(self.error_banner)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)

        self.calibration_view = CalibrationView(self.repository, self.audio_backend)
        self.test_view = TestView(self.audio_backend)
        self.report_view = ReportView(
            self.repository, self.audio_backend, results_dir=self.results_dir
        )
        self.wizard_view = TuningWizardView(
            self.repository,
            self.audio_backend,
            live_stream=self.live_stream,
            results_dir=self.results_dir,
        )
        enhancer_state = (
            initial_enhancer_state
            if initial_enhancer_state is not None
            else load_active_enhancer_settings(self.results_dir / ACTIVE_ENHANCER_FILENAME)
        )
        self.sound_control_view = SoundControlView(
            self.repository,
            self.audio_backend,
            live_stream=self.live_stream,
            results_dir=self.results_dir,
            initial_state=enhancer_state,
        )
        self.details_view = DetailsView(
            self.repository,
            self.audio_backend,
            lambda: self.sound_control_view.settings,
        )
        self.active_enhancer_settings: SoundEnhancerSettings = self.sound_control_view.settings
        self.call_controller = CallModeController(
            repository=self.repository,
            live_stream=self.live_stream,
            settings_provider=lambda: self.sound_control_view.settings,
            results_dir=self.results_dir,
            enable_hotkeys=enable_hotkeys,
            parent=self,
        )
        self._sync_details_view()
        self.details_view.set_autostart_checked(is_autostart_enabled())

        self.calibration_view.set_repository(self.repository)
        for view in (
            self.calibration_view,
            self.test_view,
            self.report_view,
            self.wizard_view,
            self.sound_control_view,
            self.details_view,
        ):
            self.stack.addWidget(view)

        self.calibration_view.start_test_requested.connect(self._on_start_test)
        self.test_view.test_completed.connect(self._on_test_completed)
        self.test_view.test_aborted.connect(self._on_test_aborted)
        self.report_view.new_test_requested.connect(self._on_new_test)
        self.wizard_view.settings_applied.connect(self._on_enhancer_settings_applied)
        self.wizard_view.back_to_main_requested.connect(self._on_wizard_closed)
        self.sound_control_view.open_wizard_requested.connect(self.open_tuning_wizard)
        self.sound_control_view.open_details_requested.connect(self.open_details_view)
        self.sound_control_view.settings_changed.connect(self._on_sound_control_changed)
        self.details_view.back_requested.connect(self.open_sound_control)
        self.details_view.headphones_changed.connect(
            self.sound_control_view.set_headphones_model
        )
        self.details_view.autostart_toggled.connect(self._on_autostart_toggled)
        self.details_view.reset_requested.connect(self.sound_control_view.reset_to_defaults)
        self.details_view.reset_call_learning_requested.connect(
            self.call_controller.reset_learning
        )
        self.details_view.call_hotkey_changed.connect(self._on_call_hotkey_changed)
        self.details_view.call_logging_toggled.connect(
            self.call_controller.set_diagnostics_logging_enabled
        )
        self.details_view.open_call_logs_requested.connect(self._open_call_logs_dir)
        self.call_controller.enable_processing_requested.connect(
            self._enable_processing_from_overlay
        )
        self.call_controller.profile_changed.connect(lambda _p: self._sync_details_view())
        self.call_controller.call_state_changed.connect(lambda _active: self._sync_tray_state())

        if start_view == "sound_control":
            self.open_sound_control()
        else:
            self._set_active_step(0)
        self.setWindowIcon(_make_tray_icon(self.active_enhancer_settings.enabled))
        if self._enable_tray:
            self._setup_tray()

    def _setup_tray(self) -> None:
        menu = QMenu(self)
        open_action = QAction("Открыть окно", self)
        open_action.triggered.connect(self.restore_from_tray)
        menu.addAction(open_action)

        toggle_action = QAction("Обработка звука (Вкл/Выкл)", self)
        toggle_action.setCheckable(True)
        toggle_action.triggered.connect(
            lambda checked: self.sound_control_view.power_button.setChecked(checked)
        )
        menu.addAction(toggle_action)

        call_action = QAction(f"Звонок ({self.call_controller.hotkey_label})", self)
        call_action.setCheckable(True)
        call_action.triggered.connect(lambda: self.call_controller.toggle_call(source="tray"))
        menu.addAction(call_action)

        autostart_action = QAction("Запускать с Windows (в трее)", self)
        autostart_action.setCheckable(True)
        autostart_action.setChecked(is_autostart_enabled())
        autostart_action.triggered.connect(self._on_autostart_toggled)
        menu.addAction(autostart_action)
        menu.addSeparator()

        quit_action = QAction("Выход", self)
        quit_action.triggered.connect(self.quit_application)
        menu.addAction(quit_action)

        tray = QSystemTrayIcon(self)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        self.tray_icon = tray
        self.tray_toggle_action = toggle_action
        self.tray_call_action = call_action
        self.tray_autostart_action = autostart_action
        self._sync_tray_state()
        tray.show()

    def _on_autostart_toggled(self, checked: bool) -> None:
        ok, _err = set_autostart_enabled(checked)
        actual = checked if ok else is_autostart_enabled()
        if self.tray_autostart_action is not None:
            self.tray_autostart_action.blockSignals(True)
            self.tray_autostart_action.setChecked(actual)
            self.tray_autostart_action.blockSignals(False)
        self.details_view.set_autostart_checked(actual)

    def _sync_tray_state(self) -> None:
        enabled = bool(self.active_enhancer_settings.enabled)
        icon = _make_tray_icon(enabled)
        self.setWindowIcon(icon)
        if self.tray_icon is not None:
            self.tray_icon.setIcon(icon)
            state_txt = "Вкл" if enabled else "Выкл"
            self.tray_icon.setToolTip(f"SpeechClarity — обработка: {state_txt}")
        if self.tray_toggle_action is not None:
            self.tray_toggle_action.blockSignals(True)
            self.tray_toggle_action.setChecked(enabled)
            self.tray_toggle_action.blockSignals(False)
        if self.tray_call_action is not None:
            self.tray_call_action.blockSignals(True)
            self.tray_call_action.setText(f"Звонок ({self.call_controller.hotkey_label})")
            self.tray_call_action.setChecked(self.call_controller.is_active)
            self.tray_call_action.blockSignals(False)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.restore_from_tray()

    def restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def quit_application(self) -> None:
        self._force_quit = True
        self.close()
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.quit()

    def _sync_details_view(self) -> None:
        text, color = self.sound_control_view.stream_status()
        self.details_view.set_stream_status(text, color)
        self.details_view.set_headphones_model(self.sound_control_view.headphones_model())
        prof = self.call_controller.profile
        self.details_view.set_call_level_status(
            self.call_controller.hotkey_label,
            self.call_controller.learning_status_text(),
            can_reset=(prof.learned_calls > 0 or bool(prof.history) or prof.bias_db != 0.0),
            logging_enabled=prof.diagnostics_logging_enabled,
        )

    def _open_call_logs_dir(self) -> None:
        logs_dir = self.call_controller.logs_dir
        logs_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir)))

    def _on_call_hotkey_changed(self, label: str) -> None:
        self.call_controller.set_hotkey_preset(label)
        self._sync_tray_state()

    def _enable_processing_from_overlay(self) -> None:
        if not self.sound_control_view.power_button.isChecked():
            self.sound_control_view.power_button.setChecked(True)
        else:
            self.sound_control_view.ensure_live_stream_synced()
        self.call_controller.refresh_processing_state()

    def _set_active_step(self, index: int) -> None:
        self.stack.setCurrentIndex(index)

    def open_sound_control(self) -> None:
        self.test_view.abort_session()
        self.report_view.stop_preview()
        self.wizard_view.stop_all()
        self.details_view.stop_preview()
        self._sync_details_view()
        self.stack.setCurrentWidget(self.sound_control_view)

    def open_details_view(self) -> None:
        self.test_view.abort_session()
        self.report_view.stop_preview()
        self.wizard_view.stop_all()
        self._sync_details_view()
        self.details_view.set_autostart_checked(is_autostart_enabled())
        self.stack.setCurrentWidget(self.details_view)

    def open_report_view(self) -> None:
        self.wizard_view.stop_all()
        self.details_view.stop_preview()
        self._set_active_step(2)

    def open_tuning_wizard(self) -> None:
        self.call_controller.end_call(immediate=True, reason="wizard_opened")
        current = self.stack.currentIndex()
        if current in (0, 2, 4):
            self._return_step_index = current
        self.test_view.abort_session()
        self.report_view.stop_preview()
        self.details_view.stop_preview()
        self.stack.setCurrentWidget(self.wizard_view)
        self.wizard_view.start_fresh_test(
            headphones_model=self.sound_control_view.headphones_model()
        )

    def _on_start_test(self, settings: SessionSettings) -> None:
        if isinstance(self.audio_backend, SoundDeviceBackend):
            self.audio_backend.device = self.calibration_view.selected_device_index()
        self._set_active_step(1)
        self.test_view.start_tone_session(settings)

    def _on_test_completed(self, profile: HearingProfile) -> None:
        self.last_profile = profile
        self._has_unapplied_profile = True
        self.report_view.set_profile(profile)
        self._set_active_step(2)

    def _on_test_aborted(self) -> None:
        self._set_active_step(0)

    def _on_new_test(self) -> None:
        self._set_active_step(0)

    def _on_sound_control_changed(self, settings: SoundEnhancerSettings) -> None:
        was_enabled = self.active_enhancer_settings.enabled
        self.active_enhancer_settings = settings
        if was_enabled and not settings.enabled and self.call_controller.is_active:
            self.call_controller.end_call(immediate=True, reason="processing_disabled")
        else:
            self.call_controller.refresh_processing_state()
        self.call_controller.schedule_reference_refresh()
        self._sync_details_view()
        self.details_view.refresh_preview_if_active()
        self._sync_tray_state()

    def _on_enhancer_settings_applied(self, settings: SoundEnhancerSettings) -> None:
        self.active_enhancer_settings = settings
        self.sound_control_view.apply_tested_settings(
            settings, save=False, notify_stream=False
        )
        self.sound_control_view.ensure_live_stream_synced()
        self.call_controller.schedule_reference_refresh()
        self._sync_tray_state()
        self.open_sound_control()

    def _on_wizard_closed(self) -> None:
        if self._return_step_index == 4:
            self.open_sound_control()
        else:
            self._set_active_step(self._return_step_index)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._enable_tray and not self._force_quit and self.tray_icon is not None:
            self.hide()
            event.ignore()
            if not self._tray_notified and self.tray_icon.isVisible():
                self._tray_notified = True
                self.tray_icon.showMessage(
                    "SpeechClarity работает в фоне",
                    "Обработка звука продолжается. Нажмите на иконку в трее, "
                    "чтобы открыть окно или выйти.",
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
            return
        self.call_controller.shutdown()
        self.test_view.abort_session()
        self.wizard_view.stop_all()
        self.details_view.stop_preview()
        self.sound_control_view.stop_all()
        if self.tray_icon is not None:
            self.tray_icon.hide()
        super().closeEvent(event)


def create_application(argv: list[str] | None = None) -> QApplication:
    """Return an existing QApplication or create a new one with the Cyan theme."""
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication(argv if argv is not None else sys.argv)
    apply_cyan_theme(app)
    return app


def run_smoke_cycle(
    *,
    dataset_dir: Path = DATASET_DIR,
    results_dir: Path = RESULTS_DIR,
) -> list[Path]:
    """Run an offline GUI smoke cycle and export results to results_dir."""
    from speechclarity.audio.fake_backend import FakeAudioBackend
    from speechclarity.audio.live_stream import FakeLiveStream

    create_application([])
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    window = MainWindow(
        audio_backend=backend,
        live_stream=live_stream,
        dataset_dir=dataset_dir,
        results_dir=results_dir,
    )
    if window.dataset_load_error is not None or window.repository is None:
        raise RuntimeError(window.dataset_load_error or "Dataset failed to load")

    window.calibration_view.test_left_button.click()
    window.calibration_view.test_right_button.click()
    window.calibration_view.start_button.click()

    while window.stack.currentWidget() is window.test_view:
        session = window.test_view.tone_session
        if session is None or session.current_prompt is None:
            raise RuntimeError("Tone sweep session ended unexpectedly during smoke cycle")
        prompt = session.current_prompt
        if prompt.ear == "left" and prompt.band_hz >= 4000:
            target = -18.0
        elif prompt.band_hz == 500:
            target = -42.0
        elif prompt.band_hz >= 4000:
            target = -26.0
        else:
            target = -32.0
        if prompt.level_dbfs >= target:
            window.test_view.heard_button.click()
        else:
            window.test_view.not_heard_button.click()

    window.report_view.play_preview(blocking=False)
    window.report_view.after_radio.setChecked(True)
    exported = window.report_view.export_all()

    # Exercise SoundControlView -> minimalist auto 5-step TuningWizardView with bypass.
    window.open_sound_control()
    if window.stack.currentWidget() is not window.sound_control_view:
        raise RuntimeError("Failed to open SoundControlView during smoke cycle")
    window.sound_control_view.wizard_button.click()
    if window.stack.currentWidget() is not window.wizard_view:
        raise RuntimeError("Failed to open TuningWizardView from SoundControlView")
    if not live_stream.is_bypassed:
        raise RuntimeError("Wizard did not enable live_stream bypass on open")

    # Step 1: minimalist Tone L/R sweep
    while window.wizard_view.current_step() == 0:
        t_session = window.wizard_view.eq_step.test_view.tone_session
        if t_session is None or t_session.current_prompt is None:
            raise RuntimeError("Wizard Step 1 ended unexpectedly during smoke cycle")
        t_prompt = t_session.current_prompt
        target = -18.0 if (t_prompt.ear == "left" and t_prompt.band_hz >= 4000) else -32.0
        if t_prompt.level_dbfs >= target:
            window.wizard_view.eq_step.test_view.heard_button.click()
        else:
            window.wizard_view.eq_step.test_view.not_heard_button.click()

    # Step 2: clean-speech 4-AFC syllables
    if window.wizard_view.current_step() != 1:
        raise RuntimeError("Wizard did not auto-advance to Step 2")
    while window.wizard_view.current_step() == 1:
        st_session = window.wizard_view.speech_tuning_step.session
        if st_session is None or st_session.current_prompt is None:
            raise RuntimeError("Wizard Step 2 ended unexpectedly during smoke cycle")
        st_prompt = st_session.current_prompt
        if st_prompt.ear == "left":
            window.wizard_view.speech_tuning_step.unheard_button.click()
        else:
            window.wizard_view.speech_tuning_step.submit_response(st_prompt.target_text)

    # Step 3: Clarity blind A/B
    if window.wizard_view.current_step() != 2:
        raise RuntimeError("Wizard did not auto-advance to Step 3")
    c_session = window.wizard_view.clarity_step.session
    if c_session is None or c_session.current_prompt is None:
        raise RuntimeError("Wizard Step 3 failed to start")
    higher = c_session.current_prompt.higher_side
    (
        window.wizard_view.clarity_step.choice_a_button
        if higher == "A"
        else window.wizard_view.clarity_step.choice_b_button
    ).click()
    window.wizard_view.clarity_step.choice_same_button.click()

    # Step 4: Dynamic boost
    if window.wizard_view.current_step() != 3:
        raise RuntimeError("Wizard did not auto-advance to Step 4")
    window.wizard_view.dynamic_step.too_quiet_button.click()
    window.wizard_view.dynamic_step.comfortable_button.click()

    # Step 5: Volume comfort
    if window.wizard_view.current_step() != 4:
        raise RuntimeError("Wizard did not auto-advance to Step 5")
    window.wizard_view.volume_step.louder_button.click()
    window.wizard_view.volume_step.comfortable_button.click()

    # Done screen: toggle Before/After and Apply
    if window.wizard_view.current_step() != 5:
        raise RuntimeError("Wizard did not auto-advance to Done screen")
    window.wizard_view.done_step.before_button.click()
    window.wizard_view.done_step.after_button.click()
    window.wizard_view.done_step.apply_button.click()

    if live_stream.is_bypassed:
        raise RuntimeError("Wizard did not disable live_stream bypass after Apply")
    if window.stack.currentWidget() is not window.sound_control_view:
        raise RuntimeError("Applying wizard settings did not return to SoundControlView")

    enhancer_path = Path(results_dir) / ACTIVE_ENHANCER_FILENAME
    if not enhancer_path.exists():
        raise RuntimeError("Smoke cycle did not save active_enhancer.json")
    saved_enhancer = SoundEnhancerSettings.load_json(enhancer_path)
    if not saved_enhancer.enabled or saved_enhancer.eq_left_db == saved_enhancer.eq_right_db:
        raise RuntimeError("Smoke cycle did not persist enabled asymmetric L/R profile")

    # Exercise CallModeController overlay/metering lifecycle without altering active_enhancer.json.
    before_bytes = enhancer_path.read_bytes()
    window.call_controller.logger.set_enabled(False)
    window.call_controller.start_call()
    if not window.call_controller.is_active or window.call_controller.overlay.isHidden():
        raise RuntimeError("CallModeController failed to activate overlay during smoke cycle")
    for idx in range(120):
        is_loud = (idx % 6) < 3
        pre_e = 10.0 ** (-18.0 / 10.0) if is_loud else 10.0 ** (-62.0 / 10.0)
        post_e = 10.0 ** (-16.0 / 10.0) if is_loud else 10.0 ** (-62.0 / 10.0)
        peak = 0.25 if is_loud else 0.001
        live_stream.inject_feature(pre_e, pre_e * 0.6, post_e, peak, 0.05)
    update = window.call_controller.poll_now()
    if update is None or update.phase not in ("provisional", "locked"):
        raise RuntimeError("CallModeController did not advance phase on synthetic speech")
    window.call_controller.overlay.louder_button.click()
    if window.call_controller.session.phase != "locked":
        raise RuntimeError("Manual overlay adjustment did not lock call session")
    window.call_controller.end_call(immediate=True)
    if not window.call_controller.overlay.isHidden():
        raise RuntimeError("Call overlay did not hide on end_call")
    call_profile_path = Path(results_dir) / CALL_AUTO_LEVEL_FILENAME
    if not call_profile_path.exists():
        raise RuntimeError("Smoke cycle did not save call_auto_level.json")
    if enhancer_path.read_bytes() != before_bytes:
        raise RuntimeError("Call mode unexpectedly modified active_enhancer.json")

    window.close()
    return exported


def main(argv: list[str] | None = None) -> int:
    """Launch the SpeechClarity desktop GUI (or --smoke self-check)."""
    args = sys.argv[1:] if argv is None else argv
    if "--smoke" in args:
        exported = run_smoke_cycle()
        print(f"Smoke OK: exported {len(exported)} files to {RESULTS_DIR}")
        return 0

    from speechclarity.audio.live_stream import SoundDeviceLiveStream

    enhancer_state = load_active_enhancer_settings(RESULTS_DIR / ACTIVE_ENHANCER_FILENAME)
    loaded_settings, _loaded, _warn = enhancer_state
    start_minimized = "--minimized" in args
    app = create_application(argv)
    app.setQuitOnLastWindowClosed(False)
    window = MainWindow(
        live_stream=SoundDeviceLiveStream(settings=loaded_settings),
        start_view="sound_control",
        enable_tray=True,
        enable_hotkeys=True,
        initial_enhancer_state=enhancer_state,
    )
    window.sound_control_view.ensure_live_stream_synced()
    window._sync_tray_state()
    if not start_minimized:
        window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
