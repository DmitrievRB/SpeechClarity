"""Periodic watchdog detecting Bluetooth/USB headphone disconnect and auto-reconnecting."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

from speechclarity.audio.devices import clean_device_label
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.domain.models import SoundEnhancerSettings

WATCHDOG_INTERVAL_MS = 2000


class StreamWatchdog(QObject):
    """Polls live stream health every ~2 s and restores streaming on device reconnect."""

    status_changed = Signal()
    device_disconnected = Signal(str)
    device_reconnected = Signal(str)

    def __init__(
        self,
        live_stream: LiveAudioStream | None,
        settings_provider: Callable[[], SoundEnhancerSettings],
        *,
        interval_ms: int = WATCHDOG_INTERVAL_MS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.live_stream = live_stream
        self._settings_provider = settings_provider
        self._awaiting_reconnect = False
        self._notified_disconnect = False
        self._lost_device_name: str | None = None
        self._stopped = False

        self._timer = QTimer(self)
        self._timer.setInterval(int(interval_ms))
        self._timer.timeout.connect(self.check_now)

    def start(self) -> None:
        self._stopped = False
        if self.live_stream is not None and not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        self._stopped = True
        if self._timer.isActive():
            self._timer.stop()

    def _display_device_name(self) -> str:
        stream = self.live_stream
        raw = (
            self._lost_device_name
            or getattr(stream, "active_output_name", None)
            or getattr(stream, "output_device_name", None)
            or self._settings_provider().output_device_name
            or "Наушники"
        )
        return clean_device_label(str(raw))

    def check_now(self) -> None:
        """Run one synchronous health/reconnect check (safe for direct test calls)."""
        stream = self.live_stream
        if self._stopped or stream is None:
            return

        if stream.is_running:
            check_fn = getattr(stream, "check_health", None)
            if callable(check_fn):
                healthy, _reason = check_fn()
                if not healthy:
                    self._awaiting_reconnect = True
                    self._lost_device_name = getattr(stream, "active_output_name", None)
                    self.status_changed.emit()
                    if not self._notified_disconnect:
                        self._notified_disconnect = True
                        self.device_disconnected.emit(self._display_device_name())
            return

        if not (self._awaiting_reconnect or getattr(stream, "device_lost", False)):
            return

        avail_fn = getattr(stream, "is_output_available", None)
        target = getattr(stream, "output_device_name", None) or self._lost_device_name
        if callable(avail_fn) and not avail_fn(target):
            return

        if stream.start():
            stream.set_bypass(not self._settings_provider().enabled)
            reconnected_name = clean_device_label(
                str(getattr(stream, "active_output_name", None) or self._display_device_name())
            )
            self._awaiting_reconnect = False
            self._notified_disconnect = False
            self._lost_device_name = None
            self.status_changed.emit()
            self.device_reconnected.emit(reconnected_name)
