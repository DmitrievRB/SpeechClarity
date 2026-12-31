"""Controller wiring CallAutoLevelSession, overlay, global hotkey, and live stream."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import QObject, QTimer, Signal

from speechclarity.audio.call_detector import (
    CallAutoDetector,
    CallSessionProvider,
    DetectedCallInfo,
    WindowsCallSessionProvider,
)
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.config import RESULTS_DIR
from speechclarity.core.call_auto_level import CallAutoLevelSession, CallSummary, TrimUpdate
from speechclarity.core.call_logger import CALL_LOGS_SUBDIR, CallDiagnosticLogger
from speechclarity.core.call_reference import (
    DEFAULT_FALLBACK_REF_PRE_DB,
    compute_enhancer_fingerprint,
    compute_reference_level_db,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.call_level import (
    CALL_AUTO_LEVEL_FILENAME,
    CallAutoLevelProfile,
    TriggerFlow,
    WatchedCallApp,
    load_call_level_profile,
)
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.call_overlay import CallAutoLevelOverlay
from speechclarity.ui.hotkey import HOTKEY_PRESETS, GlobalHotkeyManager
from speechclarity.ui.live_captions import trigger_windows_live_captions

POLL_INTERVAL_MS = 50
AUTO_DETECT_INTERVAL_MS = 2000
RETURN_RAMP_DURATION_MS = 350
RETURN_RAMP_STEP_MS = 30

RefCalculator = Callable[[StimulusRepository | None, SoundEnhancerSettings], float]


class CallModeController(QObject):
    """Owns call auto-level profile, session, overlay, hotkey, and polling timer.

    Never writes ``results/active_enhancer.json``; persists only ``call_auto_level.json``.
    """

    call_state_changed = Signal(bool)
    profile_changed = Signal(object)
    enable_processing_requested = Signal()
    _ref_ready = Signal(str, float)

    def __init__(
        self,
        *,
        repository: StimulusRepository | None,
        live_stream: LiveAudioStream | None,
        settings_provider: Callable[[], SoundEnhancerSettings],
        results_dir: Path = RESULTS_DIR,
        profile_path: Path | None = None,
        enable_hotkeys: bool = True,
        hotkey_manager: GlobalHotkeyManager | None = None,
        ref_calculator: RefCalculator | None = None,
        captions_launcher: Callable[[], bool] | None = None,
        session_provider: CallSessionProvider | None = None,
        enable_auto_detect: bool | None = None,
        auto_detect_interval_ms: int = AUTO_DETECT_INTERVAL_MS,
        auto_detect_confirm_polls: int = 2,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.live_stream = live_stream
        self._settings_provider = settings_provider
        self.results_dir = Path(results_dir)
        self.profile_path = (
            Path(profile_path)
            if profile_path is not None
            else self.results_dir / CALL_AUTO_LEVEL_FILENAME
        )
        self._ref_calculator: RefCalculator = ref_calculator or compute_reference_level_db
        self._captions_launcher: Callable[[], bool] = (
            captions_launcher or trigger_windows_live_captions
        )
        self._session_provider: CallSessionProvider = (
            session_provider or WindowsCallSessionProvider()
        )
        self._detector = CallAutoDetector(confirm_polls=auto_detect_confirm_polls)
        self._auto_detect_enabled = (
            bool(enable_auto_detect)
            if enable_auto_detect is not None
            else bool(enable_hotkeys or session_provider is not None)
        )
        self._closed = False
        self._active = False
        self._call_source: str | None = None
        self._detected_app: str | None = None
        self._detected_process: str | None = None
        self._ring_cursor = 0
        self._last_update: TrimUpdate | None = None
        self._ramp_remaining_steps = 0
        self._ramp_start_trim = 0.0
        self._ramp_total_steps = 0
        self._pending_fingerprint: str | None = None
        self._last_processing_enabled: bool | None = None

        profile, _loaded, _warn = load_call_level_profile(self.profile_path)
        self.profile: CallAutoLevelProfile = profile
        self.logger = CallDiagnosticLogger(
            self.results_dir / CALL_LOGS_SUBDIR,
            enabled=self.profile.diagnostics_logging_enabled,
        )
        self.session = CallAutoLevelSession(
            self.profile, ref_pre_db=self._resolved_cached_ref_db()
        )
        self.overlay = CallAutoLevelOverlay()
        self.hotkey = (
            hotkey_manager
            if hotkey_manager is not None
            else GlobalHotkeyManager(self.profile.hotkey, enabled=enable_hotkeys, parent=self)
        )

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._on_poll_tick)

        self._return_timer = QTimer(self)
        self._return_timer.setInterval(RETURN_RAMP_STEP_MS)
        self._return_timer.timeout.connect(self._on_return_ramp_tick)

        self._detect_timer = QTimer(self)
        self._detect_timer.setInterval(max(100, int(auto_detect_interval_ms)))
        self._detect_timer.timeout.connect(self.poll_call_detection)

        self.hotkey.triggered.connect(lambda: self.toggle_call(source="hotkey"))
        self.overlay.adjust_requested.connect(self.user_adjust)
        self.overlay.remeasure_requested.connect(self.remeasure)
        self.overlay.captions_requested.connect(self.trigger_live_captions)
        self.overlay.close_requested.connect(
            lambda: self.end_call(immediate=False, reason="overlay_close")
        )
        self.overlay.enable_processing_requested.connect(self.enable_processing_requested.emit)
        self.overlay.position_changed.connect(self._on_overlay_position_changed)
        self._ref_ready.connect(self._on_ref_ready)

        if enable_hotkeys or hotkey_manager is not None:
            self.hotkey.register()
        self._sync_auto_detect_timer()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def hotkey_label(self) -> str:
        return self.hotkey.active_label

    @property
    def last_update(self) -> TrimUpdate | None:
        return self._last_update

    @property
    def logs_dir(self) -> Path:
        return self.logger.logs_dir

    def set_diagnostics_logging_enabled(self, enabled: bool) -> None:
        """Enable or disable diagnostic call logging and persist in profile."""
        flag = bool(enabled)
        self.profile.diagnostics_logging_enabled = flag
        self.logger.set_enabled(flag)
        self.profile.save_json(self.profile_path)
        self.profile_changed.emit(self.profile)

    def set_auto_detect_calls(self, enabled: bool) -> None:
        """Enable or disable WASAPI auto-detection of active calls and persist in profile."""
        flag = bool(enabled)
        self.profile.auto_detect_calls = flag
        if not flag:
            self._detector.reset()
        self._sync_auto_detect_timer()
        self.profile.save_json(self.profile_path)
        self.profile_changed.emit(self.profile)

    def add_watched_app(
        self,
        process_name: str,
        display_name: str | None = None,
        trigger_flow: TriggerFlow = "capture",
    ) -> bool:
        """Add an application to the watched audio-stream list and persist profile."""
        try:
            app = WatchedCallApp(
                process_name=process_name,
                display_name=display_name or "",
                trigger_flow=trigger_flow,
            )
        except (ValueError, ValidationError):
            return False
        if any(existing.process_name == app.process_name for existing in self.profile.watched_apps):
            return False
        self.profile.watched_apps.append(app)
        self._sync_auto_detect_timer()
        self.profile.save_json(self.profile_path)
        self.profile_changed.emit(self.profile)
        return True

    def remove_watched_app(self, process_name: str) -> bool:
        """Remove an application from the watched list; ends auto call if it was active."""
        target = Path(process_name.strip()).name.lower()
        before = len(self.profile.watched_apps)
        self.profile.watched_apps = [
            app for app in self.profile.watched_apps if app.process_name != target
        ]
        if len(self.profile.watched_apps) == before:
            return False
        if self._active and self._call_source == "auto" and self._detected_process == target:
            self.end_call(immediate=False, reason="auto_ended")
            self._detector.reset()
        self._sync_auto_detect_timer()
        self.profile.save_json(self.profile_path)
        self.profile_changed.emit(self.profile)
        return True

    def set_watched_app_flow(self, process_name: str, trigger_flow: TriggerFlow) -> bool:
        """Update trigger_flow ('capture' or 'any') for a watched application."""
        target = Path(process_name.strip()).name.lower()
        for app in self.profile.watched_apps:
            if app.process_name == target:
                if app.trigger_flow == trigger_flow:
                    return False
                app.trigger_flow = trigger_flow
                self.profile.save_json(self.profile_path)
                self.profile_changed.emit(self.profile)
                return True
        return False

    def list_available_audio_apps(self) -> list[str]:
        """Return audio-mixer process names not yet present in watched_apps."""
        watched = {app.process_name.lower() for app in self.profile.watched_apps}
        return [
            name
            for name in self._session_provider.list_audio_processes()
            if Path(name.strip()).name.lower() not in watched
        ]

    def trigger_live_captions(self) -> bool:
        """Toggle Windows Live Captions (Win+Ctrl+L)."""
        return bool(self._captions_launcher())

    def _sync_auto_detect_timer(self) -> None:
        should_run = (
            not self._closed
            and self._auto_detect_enabled
            and self.profile.auto_detect_calls
            and bool(self.profile.watched_apps)
        )
        if should_run:
            if not self._detect_timer.isActive():
                self._detect_timer.start()
        elif self._detect_timer.isActive():
            self._detect_timer.stop()

    def poll_call_detection(self) -> DetectedCallInfo | None:
        """Check active WASAPI sessions once and auto-start or auto-end call mode."""
        if self._closed or not self.profile.auto_detect_calls or not self.profile.watched_apps:
            self._detector.reset()
            return None
        action, detected = self._detector.step(
            self._session_provider.list_active_sessions(),
            self.profile.watched_apps,
            is_call_active=self._active,
            call_source=self._call_source,
        )
        if action == "start" and detected is not None:
            self.start_call(
                source="auto",
                detected_app=detected.app_name,
                detected_process=detected.process_name,
            )
        elif action == "end":
            self.end_call(immediate=False, reason="auto_ended")
        return detected

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def set_live_stream(self, live_stream: LiveAudioStream | None) -> None:
        self.live_stream = live_stream
        self.refresh_processing_state()

    def _base_volume_db(self) -> float:
        return float(self._settings_provider().volume_db)

    def _resolved_cached_ref_db(self) -> float:
        current_fp = compute_enhancer_fingerprint(self._settings_provider())
        if self.profile.ref_pre_db is not None and self.profile.enhancer_fingerprint == current_fp:
            return float(self.profile.ref_pre_db)
        return DEFAULT_FALLBACK_REF_PRE_DB

    def _is_processing_enabled(self) -> bool:
        settings = self._settings_provider()
        stream = self.live_stream
        return bool(
            settings.enabled
            and stream is not None
            and stream.is_running
            and not stream.is_bypassed
        )

    def _reset_ring_cursor(self) -> None:
        stream = self.live_stream
        ring = stream.feature_ring if stream is not None else None
        self._ring_cursor = ring.write_index if ring is not None else 0

    def _stop_return_ramp(self) -> None:
        if self._return_timer.isActive():
            self._return_timer.stop()
        self._ramp_remaining_steps = 0

    def toggle_call(self, *, source: str = "manual") -> None:
        if self._active:
            self.end_call(immediate=False, reason=source)
        else:
            self.start_call(source=source)

    def start_call(
        self,
        *,
        source: str = "manual",
        detected_app: str | None = None,
        detected_process: str | None = None,
    ) -> TrimUpdate | None:
        """Start call auto-leveling, enable metering, show overlay without stealing focus."""
        if self._closed:
            return None
        self._stop_return_ramp()
        if self._active:
            return self._last_update

        self.session.set_ref_pre_db(self._resolved_cached_ref_db())
        self.schedule_reference_refresh()
        base_volume_db = self._base_volume_db()
        update = self.session.start_call(base_volume_db)
        self._last_update = update
        self._active = True
        self._call_source = source
        self._detected_app = detected_app
        self._detected_process = (
            Path(detected_process.strip()).name.lower() if detected_process else None
        )
        self._reset_ring_cursor()

        processing = self._is_processing_enabled()
        self._last_processing_enabled = processing
        self.logger.start_call(
            source=source,
            ref_pre_db=self.session.ref_pre_db,
            base_volume_db=base_volume_db,
            bias_db=self.profile.bias_db,
            learned_calls=self.profile.learned_calls,
            enhancer_fingerprint=self.profile.enhancer_fingerprint,
            processing_enabled=processing,
            hotkey_label=self.hotkey.active_label,
        )
        if self.live_stream is not None:
            self.live_stream.set_call_trim_db(0.0)
            self.live_stream.set_metering_enabled(processing)

        self._poll_timer.start()
        self.overlay.set_collapsed(False)
        self.overlay.apply_update(
            update,
            base_volume_db=base_volume_db,
            processing_enabled=processing,
            detected_app=self._detected_app,
        )
        self.overlay.restore_position(self.profile.overlay_pos)
        self.overlay.show()
        self.call_state_changed.emit(True)
        return update

    def poll_now(self) -> TrimUpdate | None:
        """Drain unread metering features once and update trim/overlay."""
        return self._on_poll_tick()

    def _on_poll_tick(self) -> TrimUpdate | None:
        if not self._active:
            return None
        processing = self._is_processing_enabled()
        stream = self.live_stream
        if not processing or stream is None:
            if stream is not None:
                stream.set_metering_enabled(False)
            if self._last_update is not None:
                self.overlay.apply_update(
                    self._last_update,
                    base_volume_db=self._base_volume_db(),
                    processing_enabled=False,
                    detected_app=self._detected_app,
                )
            return self._last_update

        stream.set_metering_enabled(True)
        ring = stream.feature_ring
        if ring is None:
            return self._last_update

        batch, new_cursor, overrun = ring.read_since(self._ring_cursor)
        self._ring_cursor = new_cursor
        if len(batch) > 0:
            update = self.session.push_frames(batch)
            self._last_update = update
            self.logger.log_poll(batch, update, overrun=overrun)
            stream.set_call_trim_db(update.target_trim_db)
            self.overlay.apply_update(
                update,
                base_volume_db=self._base_volume_db(),
                processing_enabled=True,
                detected_app=self._detected_app,
            )
        return self._last_update

    def user_adjust(self, step_db: float) -> TrimUpdate | None:
        if not self._active:
            return None
        trim_before = float(self.session.current_trim_db)
        update = self.session.user_adjust(step_db)
        self._last_update = update
        self.logger.log_user_adjust(step_db=step_db, trim_before=trim_before, update=update)
        if self.live_stream is not None:
            self.live_stream.set_call_trim_db(update.target_trim_db)
        self.overlay.apply_update(
            update,
            base_volume_db=self._base_volume_db(),
            processing_enabled=self._is_processing_enabled(),
            detected_app=self._detected_app,
        )
        return update

    def remeasure(self) -> TrimUpdate | None:
        if not self._active:
            return None
        prev_phase = self.session.phase
        prev_trim_db = float(self.session.current_trim_db)
        self._reset_ring_cursor()
        update = self.session.remeasure()
        self._last_update = update
        if self.live_stream is not None:
            self.live_stream.set_call_trim_db(update.target_trim_db)
        self.logger.log_remeasure(
            prev_phase=prev_phase, prev_trim_db=prev_trim_db, update=update
        )
        self.overlay.apply_update(
            update,
            base_volume_db=self._base_volume_db(),
            processing_enabled=self._is_processing_enabled(),
            detected_app=self._detected_app,
        )
        return update

    def refresh_processing_state(self) -> None:
        """Sync metering and overlay disabled banner with live_stream / power state."""
        if not self._active:
            return
        processing = self._is_processing_enabled()
        if processing != self._last_processing_enabled:
            self._last_processing_enabled = processing
            self.logger.log_processing_state(
                processing_enabled=processing, update=self._last_update
            )
        if self.live_stream is not None:
            self.live_stream.set_metering_enabled(processing)
            if processing:
                self._reset_ring_cursor()
        if self._last_update is not None:
            self.overlay.apply_update(
                self._last_update,
                base_volume_db=self._base_volume_db(),
                processing_enabled=processing,
                detected_app=self._detected_app,
            )

    def end_call(self, *, immediate: bool = False, reason: str = "manual") -> CallSummary | None:
        """End the active call, save profile, hide overlay, and return trim to 0 dB."""
        if not self._active:
            if immediate:
                self._stop_return_ramp()
                if self.live_stream is not None:
                    self.live_stream.set_metering_enabled(False)
                    self.live_stream.set_call_trim_db(0.0)
            return None

        self._poll_timer.stop()
        if self.live_stream is not None:
            self.live_stream.set_metering_enabled(False)

        if self._call_source == "auto" and reason not in ("auto_ended", "shutdown"):
            self._detector.suppress_active_auto_call()
        start_trim = float(self.session.current_trim_db)
        bias_before = float(self.profile.bias_db)
        summary = self.session.end_call()
        self.logger.end_call(reason=reason, summary=summary, bias_before=bias_before)
        self._active = False
        self._call_source = None
        self._detected_app = None
        self._detected_process = None
        self._last_update = None
        self._last_processing_enabled = None
        self.profile.save_json(self.profile_path)
        self.overlay.hide()

        if immediate or abs(start_trim) < 1e-4 or self.live_stream is None:
            self._stop_return_ramp()
            if self.live_stream is not None:
                self.live_stream.set_call_trim_db(0.0)
        else:
            steps = max(1, int(round(RETURN_RAMP_DURATION_MS / RETURN_RAMP_STEP_MS)))
            self._ramp_start_trim = start_trim
            self._ramp_total_steps = steps
            self._ramp_remaining_steps = steps
            self._return_timer.start()

        self.profile_changed.emit(self.profile)
        self.call_state_changed.emit(False)
        return summary

    def _on_return_ramp_tick(self) -> None:
        if self.live_stream is None or self._ramp_remaining_steps <= 1:
            self._stop_return_ramp()
            if self.live_stream is not None:
                self.live_stream.set_call_trim_db(0.0)
            return
        self._ramp_remaining_steps -= 1
        fraction = self._ramp_remaining_steps / max(1, self._ramp_total_steps)
        self.live_stream.set_call_trim_db(self._ramp_start_trim * fraction)

    def schedule_reference_refresh(self) -> bool:
        """Recompute ref_pre_db in a background thread if enhancer fingerprint changed."""
        if self._closed:
            return False
        settings = self._settings_provider().model_copy(deep=True)
        fp = compute_enhancer_fingerprint(settings)
        if self.profile.ref_pre_db is not None and self.profile.enhancer_fingerprint == fp:
            return False
        if self._pending_fingerprint == fp:
            return False
        self._pending_fingerprint = fp
        repo = self.repository

        def _worker() -> None:
            try:
                ref_db = float(self._ref_calculator(repo, settings))
            except Exception:
                ref_db = DEFAULT_FALLBACK_REF_PRE_DB
            if not self._closed:
                self._ref_ready.emit(fp, ref_db)

        threading.Thread(target=_worker, daemon=True, name="sc-call-ref").start()
        return True

    def _on_ref_ready(self, fingerprint: str, ref_db: float) -> None:
        if self._closed:
            return
        self._pending_fingerprint = None
        current_fp = compute_enhancer_fingerprint(self._settings_provider())
        if fingerprint != current_fp:
            return
        self.profile.enhancer_fingerprint = fingerprint
        self.profile.ref_pre_db = round(float(ref_db), 2)
        self.session.set_ref_pre_db(self.profile.ref_pre_db)
        self.profile.save_json(self.profile_path)
        self.profile_changed.emit(self.profile)

    def _on_overlay_position_changed(self, x: int, y: int) -> None:
        self.profile.overlay_pos = (int(x), int(y))
        self.profile.save_json(self.profile_path)

    def set_hotkey_preset(self, label: str) -> bool:
        """Apply a hotkey preset by label, re-register, and persist profile."""
        spec = next((item for item in HOTKEY_PRESETS if item.label == label), None)
        if spec is None:
            return False
        self.profile.hotkey = spec.model_copy(deep=True)
        self.hotkey.set_spec(self.profile.hotkey)
        self.profile.save_json(self.profile_path)
        self.profile_changed.emit(self.profile)
        return True

    def reset_learning(self) -> None:
        """Reset learned bias and call history while preserving overlay/hotkey settings."""
        self.profile.bias_db = 0.0
        self.profile.learned_calls = 0
        self.profile.history.clear()
        self.profile.save_json(self.profile_path)
        self.profile_changed.emit(self.profile)

    def learning_status_text(self) -> str:
        if self.profile.learned_calls == 0:
            return "Обучение: пока нет данных (подстраивается после ручных правок)"
        return (
            f"Обучено звонков: {self.profile.learned_calls} · "
            f"поправка {self.profile.bias_db:+.1f} дБ"
        )

    def shutdown(self) -> None:
        """Stop timers, end active call with immediate trim reset, and release hotkey."""
        self._closed = True
        self._detect_timer.stop()
        self.end_call(immediate=True, reason="shutdown")
        self.hotkey.unregister()
        self.overlay.hide()
        self.overlay.close()
