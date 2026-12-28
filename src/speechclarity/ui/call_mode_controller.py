"""Controller wiring CallAutoLevelSession, overlay, global hotkey, and live stream."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.config import RESULTS_DIR
from speechclarity.core.call_auto_level import CallAutoLevelSession, CallSummary, TrimUpdate
from speechclarity.core.call_reference import (
    DEFAULT_FALLBACK_REF_PRE_DB,
    compute_enhancer_fingerprint,
    compute_reference_level_db,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.call_level import (
    CALL_AUTO_LEVEL_FILENAME,
    CallAutoLevelProfile,
    load_call_level_profile,
)
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.call_overlay import CallAutoLevelOverlay
from speechclarity.ui.hotkey import DEFAULT_CALL_HOTKEY, HOTKEY_PRESETS, GlobalHotkeyManager

POLL_INTERVAL_MS = 50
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
        self._closed = False
        self._active = False
        self._ring_cursor = 0
        self._last_update: TrimUpdate | None = None
        self._ramp_remaining_steps = 0
        self._ramp_start_trim = 0.0
        self._ramp_total_steps = 0
        self._pending_fingerprint: str | None = None

        profile, loaded, _warn = load_call_level_profile(self.profile_path)
        if not loaded:
            profile.hotkey = DEFAULT_CALL_HOTKEY.model_copy(deep=True)
        self.profile: CallAutoLevelProfile = profile
        initial_ref = (
            float(profile.ref_pre_db)
            if profile.ref_pre_db is not None
            else DEFAULT_FALLBACK_REF_PRE_DB
        )
        self.session = CallAutoLevelSession(self.profile, ref_pre_db=initial_ref)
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

        self.hotkey.triggered.connect(self.toggle_call)
        self.overlay.adjust_requested.connect(self.user_adjust)
        self.overlay.remeasure_requested.connect(self.remeasure)
        self.overlay.close_requested.connect(lambda: self.end_call(immediate=False))
        self.overlay.enable_processing_requested.connect(self.enable_processing_requested.emit)
        self.overlay.position_changed.connect(self._on_overlay_position_changed)
        self._ref_ready.connect(self._on_ref_ready)

        if enable_hotkeys or hotkey_manager is not None:
            self.hotkey.register()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def hotkey_label(self) -> str:
        return self.hotkey.active_label

    @property
    def last_update(self) -> TrimUpdate | None:
        return self._last_update

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def set_live_stream(self, live_stream: LiveAudioStream | None) -> None:
        self.live_stream = live_stream
        self.refresh_processing_state()

    def _base_volume_db(self) -> float:
        return float(self._settings_provider().volume_db)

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

    def toggle_call(self) -> None:
        if self._active:
            self.end_call(immediate=False)
        else:
            self.start_call()

    def start_call(self) -> TrimUpdate | None:
        """Start call auto-leveling, enable metering, show overlay without stealing focus."""
        if self._closed:
            return None
        self._stop_return_ramp()
        if self._active:
            return self._last_update

        self.schedule_reference_refresh()
        update = self.session.start_call(self._base_volume_db())
        self._last_update = update
        self._active = True
        self._reset_ring_cursor()

        processing = self._is_processing_enabled()
        if self.live_stream is not None:
            self.live_stream.set_call_trim_db(0.0)
            self.live_stream.set_metering_enabled(processing)

        self._poll_timer.start()
        self.overlay.set_collapsed(False)
        self.overlay.apply_update(
            update, base_volume_db=self._base_volume_db(), processing_enabled=processing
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
                )
            return self._last_update

        stream.set_metering_enabled(True)
        ring = stream.feature_ring
        if ring is None:
            return self._last_update

        batch, new_cursor, _overrun = ring.read_since(self._ring_cursor)
        self._ring_cursor = new_cursor
        if len(batch) > 0:
            update = self.session.push_frames(batch)
            self._last_update = update
            stream.set_call_trim_db(update.target_trim_db)
            self.overlay.apply_update(
                update, base_volume_db=self._base_volume_db(), processing_enabled=True
            )
        return self._last_update

    def user_adjust(self, step_db: float) -> TrimUpdate | None:
        if not self._active:
            return None
        update = self.session.user_adjust(step_db)
        self._last_update = update
        if self.live_stream is not None:
            self.live_stream.set_call_trim_db(update.target_trim_db)
        self.overlay.apply_update(
            update,
            base_volume_db=self._base_volume_db(),
            processing_enabled=self._is_processing_enabled(),
        )
        return update

    def remeasure(self) -> TrimUpdate | None:
        if not self._active:
            return None
        self._reset_ring_cursor()
        update = self.session.remeasure()
        self._last_update = update
        self.overlay.apply_update(
            update,
            base_volume_db=self._base_volume_db(),
            processing_enabled=self._is_processing_enabled(),
        )
        return update

    def refresh_processing_state(self) -> None:
        """Sync metering and overlay disabled banner with live_stream / power state."""
        if not self._active:
            return
        processing = self._is_processing_enabled()
        if self.live_stream is not None:
            self.live_stream.set_metering_enabled(processing)
            if processing:
                self._reset_ring_cursor()
        if self._last_update is not None:
            self.overlay.apply_update(
                self._last_update,
                base_volume_db=self._base_volume_db(),
                processing_enabled=processing,
            )

    def end_call(self, *, immediate: bool = False) -> CallSummary | None:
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

        start_trim = float(self.session.current_trim_db)
        summary = self.session.end_call()
        self._active = False
        self._last_update = None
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
        self.end_call(immediate=True)
        self.hotkey.unregister()
        self.overlay.hide()
        self.overlay.close()
