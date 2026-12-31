"""Locks and safely restores Windows system volume around hearing tests."""

from __future__ import annotations

from speechclarity.audio.volume import VolumeController, VolumeState


class VolumeGuard:
    """Snapshots system volume on test start, keeps it fixed, and restores on exit."""

    def __init__(
        self,
        controller: VolumeController | None = None,
        *,
        target_percent: float | None = None,
    ) -> None:
        self._controller = controller
        self._target_percent = target_percent
        self._saved: VolumeState | None = None
        self._locked_percent: float | None = None

    @property
    def saved_state(self) -> VolumeState | None:
        return self._saved

    @property
    def locked_percent(self) -> float | None:
        return self._locked_percent

    @property
    def is_locked(self) -> bool:
        return self._saved is not None

    def set_controller(self, controller: VolumeController | None) -> None:
        self._controller = controller

    def lock(self, *, target_percent: float | None = None) -> VolumeState | None:
        """Capture current system volume (once) and optionally move to target_percent."""
        ctrl = self._controller
        if ctrl is None:
            return None
        effective_target = self._target_percent if target_percent is None else target_percent
        try:
            if self._saved is None:
                self._saved = ctrl.get_volume()
            if effective_target is not None:
                state = ctrl.set_volume_percent(effective_target)
                self._locked_percent = state.percent
            else:
                self._locked_percent = self._saved.percent
        except Exception:
            self._saved = None
            self._locked_percent = None
            return None
        return self._saved

    def ensure_locked(self) -> None:
        """Re-apply the locked volume if the user accidentally bumped it mid-test."""
        ctrl = self._controller
        if ctrl is None or self._saved is None or self._locked_percent is None:
            return
        try:
            current = ctrl.get_volume()
            if abs(current.percent - self._locked_percent) > 0.5:
                ctrl.set_volume_percent(self._locked_percent)
            if self._target_percent is None and current.muted != self._saved.muted:
                ctrl.set_mute(self._saved.muted)
        except Exception:
            return

    def restore(self) -> bool:
        """Restore captured pre-test system volume and mute state."""
        ctrl = self._controller
        saved = self._saved
        self._saved = None
        self._locked_percent = None
        if ctrl is None or saved is None:
            return False
        try:
            current = ctrl.get_volume()
            if abs(current.percent - saved.percent) > 0.1:
                ctrl.set_volume_percent(saved.percent)
            if saved.muted:
                ctrl.set_mute(True)
            elif current.muted:
                ctrl.set_mute(False)
            return True
        except Exception:
            return False

    def badge_text(self) -> str | None:
        """Return a concise Russian badge string without forbidden dB/Hz tokens."""
        if self._saved is None or self._locked_percent is None:
            return None
        if self._saved.muted and self._target_percent is None:
            return "Звук Windows выключен — включите перед тестом"
        pct = int(round(self._locked_percent))
        return f"Громкость зафиксирована: {pct}%"
