"""Pulsing visual signal lamp widget for minimalist hearing test steps."""

from __future__ import annotations

import math

import numpy as np
from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QRadialGradient

_PULSE_INTERVAL_MS = 65


def audio_duration_ms(
    audio: np.ndarray,
    sample_rate_hz: int,
    *,
    minimum_ms: int = 250,
) -> int:
    """Compute playback duration in milliseconds for a mono or stereo array."""
    samples = int(np.asarray(audio).shape[0]) if np.asarray(audio).ndim > 0 else 0
    sr = max(1, int(sample_rate_hz))
    return max(int(minimum_ms), int(round((samples / sr) * 1000.0)))


class _LampCircle(qw.QWidget):
    """Custom-painted glowing circle with smooth pulse while active."""

    def __init__(
        self,
        *,
        diameter: int = 56,
        active_color: str = "#22d3ee",
        idle_color: str = "#1e293b",
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._diameter = int(diameter)
        self._halo_margin = max(12, self._diameter // 3)
        self._active_color = QColor(active_color)
        self._idle_color = QColor(idle_color)
        self._lit = False
        self._phase = 0.0
        size = self._diameter + 2 * self._halo_margin
        self.setFixedSize(size, size)

    def set_active_color(self, color: str) -> None:
        self._active_color = QColor(color)
        self.update()

    def set_state(self, *, lit: bool, phase: float) -> None:
        self._lit = lit
        self._phase = phase
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        base_r = self._diameter / 2.0

        if self._lit:
            pulse = 0.5 + 0.5 * math.sin(self._phase)
            halo_r = base_r + self._halo_margin * (0.55 + 0.45 * pulse)
            grad = QRadialGradient(cx, cy, halo_r)
            glow = QColor(self._active_color)
            glow.setAlpha(int(120 + 70 * pulse))
            mid = QColor(self._active_color)
            mid.setAlpha(int(55 + 35 * pulse))
            edge = QColor(self._active_color)
            edge.setAlpha(0)
            grad.setColorAt(0.0, glow)
            grad.setColorAt(0.55, mid)
            grad.setColorAt(1.0, edge)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawEllipse(
                int(round(cx - halo_r)),
                int(round(cy - halo_r)),
                int(round(2 * halo_r)),
                int(round(2 * halo_r)),
            )
            core = QColor(self._active_color).lighter(int(108 + 16 * pulse))
            border = QColor("#cffafe")
        else:
            core = self._idle_color
            border = QColor("#334155")

        painter.setBrush(core)
        painter.setPen(border)
        painter.drawEllipse(
            int(round(cx - base_r)),
            int(round(cy - base_r)),
            int(round(self._diameter)),
            int(round(self._diameter)),
        )
        painter.end()


class SignalLampWidget(qw.QWidget):
    """Pulsing indicator lamp: lights up while audio plays, dims while waiting."""

    def __init__(
        self,
        label: str = "",
        *,
        diameter: int = 56,
        active_color: str = "#22d3ee",
        idle_color: str = "#1e293b",
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._lit = False
        self._phase = 0.0
        self._token = 0

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(_PULSE_INTERVAL_MS)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        layout = qw.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._circle = _LampCircle(
            diameter=diameter,
            active_color=active_color,
            idle_color=idle_color,
            parent=self,
        )
        layout.addWidget(self._circle, alignment=Qt.AlignmentFlag.AlignCenter)

        self.caption_label = qw.QLabel(label)
        self.caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #e4e4e7;")
        layout.addWidget(self.caption_label, alignment=Qt.AlignmentFlag.AlignCenter)
        self.set_label(label)

    @property
    def is_lit(self) -> bool:
        return self._lit

    def label(self) -> str:
        return self.caption_label.text()

    def set_active_color(self, color: str) -> None:
        """Update the glowing color used when the lamp is lit."""
        self._circle.set_active_color(color)

    def set_label(self, text: str) -> None:
        clean = text.strip()
        self.caption_label.setText(clean)
        self.caption_label.setVisible(bool(clean))

    def set_lit(self, lit: bool) -> None:
        """Immediately turn the lamp on (pulsing) or off (dimmed)."""
        self._token += 1
        self._apply_lit(bool(lit))

    def pulse_for(self, duration_ms: int) -> None:
        """Light up the lamp for duration_ms milliseconds, then dim automatically."""
        self._token += 1
        token = self._token
        self._apply_lit(True)
        delay = max(100, int(duration_ms))
        QTimer.singleShot(delay, lambda: self._expire(token))

    def stop(self) -> None:
        """Cancel any scheduled dim timer and turn off the lamp immediately."""
        self._token += 1
        self._apply_lit(False)

    def _apply_lit(self, lit: bool) -> None:
        self._lit = lit
        if lit:
            self._phase = 0.0
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._phase = 0.0
        self._circle.set_state(lit=lit, phase=self._phase)

    def _on_pulse_tick(self) -> None:
        self._phase += 0.45
        self._circle.set_state(lit=self._lit, phase=self._phase)

    def _expire(self, token: int) -> None:
        if token == self._token:
            self._apply_lit(False)
