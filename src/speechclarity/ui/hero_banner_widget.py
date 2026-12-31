"""Frameless hero banner: seamless sound waves (cable) + clickable headphones."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from PySide6 import QtWidgets as qw
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)

from speechclarity.config import DEFAULT_HEADPHONES_MODEL
from speechclarity.ui.theme import BG_DARK, CYAN, TEXT_MUTED

_BANNER_HEIGHT = 204
_WRAPPER_PREFIX_RE = re.compile(
    r"^\s*(?:динамики|наушники|speakers|headphones|headset)\s*\((.+)\)\s*$",
    re.IGNORECASE,
)


def clean_headphones_name(raw: str) -> str:
    """Strip Windows device wrappers like 'Динамики (Sony WH-1000XM5)' -> 'Sony WH-1000XM5'."""
    cleaned = raw.strip()
    match = _WRAPPER_PREFIX_RE.match(cleaned)
    if match:
        inner = match.group(1).strip()
        if inner:
            return inner
    return cleaned or DEFAULT_HEADPHONES_MODEL


def resolve_hero_banner_path() -> Path | None:
    """Locate hero_banner.png across source tree, frozen bundle, and docs fallback."""
    candidates: list[Path] = [Path(__file__).resolve().parent / "assets" / "hero_banner.png"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        candidates.append(Path(meipass) / "speechclarity" / "ui" / "assets" / "hero_banner.png")
    if len(Path(__file__).resolve().parents) >= 4:
        candidates.append(
            Path(__file__).resolve().parents[3] / "docs" / "images" / "hero_banner.png"
        )
    for path in candidates:
        if path.exists():
            return path
    return None


class _HeadphonesHitButton(qw.QPushButton):
    """Transparent button whose hit area matches the elliptical headphones silhouette."""

    def __init__(self, on_hover, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_hover = on_hover
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setFlat(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(
            "QPushButton, QPushButton:hover, QPushButton:pressed, QPushButton:checked {"
            "  background: transparent; border: none; padding: 0; margin: 0;"
            "}"
        )

    def hitButton(self, pos) -> bool:  # noqa: N802
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        nx = (pos.x() - w * 0.5) / (w * 0.48)
        ny = (pos.y() - h * 0.5) / (h * 0.48)
        return (nx * nx + ny * ny) <= 1.0

    def enterEvent(self, event) -> None:  # noqa: N802
        self._on_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._on_hover(False)
        super().leaveEvent(event)


class HeroPowerBannerWidget(qw.QWidget):
    """Frameless visual: extended Cyan waves on the left, clickable headphones on the right."""

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(_BANNER_HEIGHT)
        self.setMinimumWidth(520)
        self._enabled = False
        self._hovered = False
        self._image_rect = QRect()
        self._banner_path = resolve_hero_banner_path()
        self.banner_pixmap = (
            QPixmap(str(self._banner_path)) if self._banner_path is not None else QPixmap()
        )
        self._build_ui()
        self.set_enabled_state(False)
        self._reposition_headphones_controls()

    def _build_ui(self) -> None:
        # Left text overlay sitting over the extended sound waves.
        self.left_panel = qw.QWidget(self)
        self.left_panel.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.left_panel.setStyleSheet("background: transparent;")
        left_layout = qw.QVBoxLayout(self.left_panel)
        left_layout.setContentsMargins(6, 18, 8, 8)
        left_layout.setSpacing(4)

        self.cable_title_label = qw.QLabel("Состояние звука")
        self.cable_title_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 12px; font-weight: 700;"
        )
        left_layout.addWidget(self.cable_title_label)

        self.stream_status_label = qw.QLabel("")
        self.stream_status_label.setWordWrap(True)
        self.stream_status_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.stream_status_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 13px; font-weight: 600;"
        )
        left_layout.addWidget(self.stream_status_label)
        left_layout.addStretch(1)

        # Clickable headphones area (no rectangular hover, no hand cursor).
        self.power_button = _HeadphonesHitButton(self._set_hovered, parent=self)
        self.power_button.setToolTip("Нажмите на наушники, чтобы включить или выключить обработку")

        # Model label nestled inside the headphones arch, just above the earcups.
        self.headphones_label = qw.QLabel(DEFAULT_HEADPHONES_MODEL, parent=self)
        self.headphones_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.headphones_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.headphones_label.setWordWrap(True)
        self.headphones_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 700; background: transparent;"
        )

    def _set_hovered(self, hovered: bool) -> None:
        if self._hovered != hovered:
            self._hovered = hovered
            self.update()

    def _compute_image_rect(self) -> QRect:
        if self.banner_pixmap.isNull():
            w = int(self.width() * 0.56)
            return QRect(self.width() - w, 0, w, self.height())
        scaled_size = self.banner_pixmap.size().scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio
        )
        img_x = max(0, self.width() - scaled_size.width())
        img_y = (self.height() - scaled_size.height()) // 2
        return QRect(img_x, img_y, scaled_size.width(), scaled_size.height())

    def _reposition_headphones_controls(self) -> None:
        img = self._compute_image_rect()
        self._image_rect = img

        # Position the left cable text panel without overlapping the headphones.
        hp_left = int(round(img.x() + img.width() * 0.56))
        self.left_panel.setGeometry(0, 0, max(200, hp_left - 8), self.height())

        # Hit box matches the visible headphones silhouette inside hero_banner.png.
        hx = int(round(img.x() + img.width() * 0.58))
        hy = int(round(img.y() + img.height() * 0.14))
        hw = int(round(img.width() * 0.36))
        hh = int(round(img.height() * 0.72))
        self.power_button.setGeometry(hx, hy, max(64, hw), max(64, hh))

        # Model label sits inside the arch, just above the earcups.
        lw = max(84, int(round(hw * 0.86)))
        lx = hx + (hw - lw) // 2
        ly = hy + int(round(hh * 0.30))
        self.headphones_label.setGeometry(lx, ly, lw, 30)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._reposition_headphones_controls()

    def set_enabled_state(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if self.power_button.isChecked() != self._enabled:
            self.power_button.blockSignals(True)
            self.power_button.setChecked(self._enabled)
            self.power_button.blockSignals(False)
        if self._enabled:
            self.cable_title_label.setStyleSheet(
                f"color: {CYAN}; font-size: 12px; font-weight: 700;"
            )
            self.headphones_label.setStyleSheet(
                "color: #cffafe; font-size: 11px; font-weight: 700; "
                "background: rgba(8, 22, 38, 120); border-radius: 6px; padding: 1px 4px;"
            )
        else:
            self.cable_title_label.setStyleSheet(
                f"color: {TEXT_MUTED}; font-size: 12px; font-weight: 700;"
            )
            self.headphones_label.setStyleSheet(
                "color: #cbd5e1; font-size: 11px; font-weight: 700; "
                "background: rgba(11, 18, 32, 185); border-radius: 6px; padding: 1px 4px;"
            )
        self.update()

    def set_cable_status(self, text: str, color: str) -> None:
        self.stream_status_label.setText(text)
        self.stream_status_label.setStyleSheet(
            f"color: {color}; font-size: 13px; font-weight: 600; background: transparent;"
        )

    def set_headphones_text(self, name: str, enabled: bool) -> None:
        clean = clean_headphones_name(name)
        if len(clean) > 22:
            clean = f"{clean[:21]}…"
        self.headphones_label.setText(clean)
        self.headphones_label.setToolTip(name)
        self.set_enabled_state(enabled)

    def _draw_extended_waves(self, painter: QPainter, end_x: float) -> None:
        if end_x <= 24:
            return
        cy = self.height() * 0.62
        alpha_scale = 1.0 if self._enabled else 0.28
        specs = (
            (18.0, 2.0, 0.0, QColor(34, 211, 238, int(115 * alpha_scale)), 1.6),
            (12.0, 2.6, 1.3, QColor(45, 212, 191, int(85 * alpha_scale)), 1.2),
            (22.0, 1.7, 2.4, QColor(99, 102, 241, int(90 * alpha_scale)), 1.4),
            (9.0, 3.2, 0.6, QColor(34, 211, 238, int(55 * alpha_scale)), 0.9),
        )
        steps = max(40, int(end_x / 4))
        for amp, freq, phase, color, width in specs:
            path = QPainterPath()
            for i in range(steps + 1):
                t = i / steps
                x = t * end_x
                env = math.sin(t * math.pi * 0.5) ** 1.35
                y = cy + math.sin(t * freq * math.pi * 2.0 + phase) * amp * env
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            grad = QLinearGradient(0.0, cy, end_x, cy)
            fade = QColor(color)
            fade.setAlpha(0)
            grad.setColorAt(0.0, fade)
            grad.setColorAt(0.28, color)
            grad.setColorAt(0.9, color)
            grad.setColorAt(1.0, fade)
            painter.setPen(QPen(grad, width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        bg = QColor(BG_DARK)
        painter.fillRect(self.rect(), bg)

        img = self._image_rect if not self._image_rect.isEmpty() else self._compute_image_rect()

        # Soft radial hover/active glow centered right on the headphones (no box).
        hp_center = QPointF(
            img.x() + img.width() * 0.76,
            img.y() + img.height() * 0.52,
        )
        if self._hovered:
            glow_r = max(img.height() * 0.52, 92.0)
            hover_glow = QRadialGradient(hp_center, glow_r)
            hover_glow.setColorAt(0.0, QColor(34, 211, 238, 95 if self._enabled else 60))
            hover_glow.setColorAt(0.55, QColor(34, 211, 238, 28))
            hover_glow.setColorAt(1.0, QColor(34, 211, 238, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(hover_glow)
            painter.drawEllipse(hp_center, glow_r, glow_r)

        if not self.banner_pixmap.isNull():
            scaled = self.banner_pixmap.scaled(
                img.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.drawPixmap(img.x(), img.y(), scaled)

            # Fade left edge of the image seamlessly into BG_DARK.
            left_fade = QLinearGradient(img.x(), 0.0, img.x() + img.width() * 0.42, 0.0)
            left_fade.setColorAt(0.0, bg)
            left_fade.setColorAt(0.45, QColor(bg.red(), bg.green(), bg.blue(), 190))
            left_fade.setColorAt(1.0, QColor(bg.red(), bg.green(), bg.blue(), 0))
            painter.fillRect(QRectF(img.x(), 0.0, img.width() * 0.45, self.height()), left_fade)

            # Soft top/bottom/right vignette to erase any rectangular edge.
            top_fade = QLinearGradient(0.0, 0.0, 0.0, 26.0)
            top_fade.setColorAt(0.0, bg)
            top_fade.setColorAt(1.0, QColor(bg.red(), bg.green(), bg.blue(), 0))
            painter.fillRect(QRectF(0.0, 0.0, self.width(), 26.0), top_fade)

            bot_fade = QLinearGradient(0.0, self.height() - 26.0, 0.0, self.height())
            bot_fade.setColorAt(0.0, QColor(bg.red(), bg.green(), bg.blue(), 0))
            bot_fade.setColorAt(1.0, bg)
            painter.fillRect(QRectF(0.0, self.height() - 26.0, self.width(), 26.0), bot_fade)

            right_fade = QLinearGradient(self.width() - 24.0, 0.0, self.width(), 0.0)
            right_fade.setColorAt(0.0, QColor(bg.red(), bg.green(), bg.blue(), 0))
            right_fade.setColorAt(1.0, bg)
            painter.fillRect(QRectF(self.width() - 24.0, 0.0, 24.0, self.height()), right_fade)

        # Extend flowing sound waves from left edge smoothly into the banner.
        self._draw_extended_waves(painter, img.x() + img.width() * 0.48)

        # When switched off, softly dim the entire headphones + waves visual.
        if not self._enabled:
            painter.fillRect(self.rect(), QColor(11, 18, 32, 145))

        painter.end()
