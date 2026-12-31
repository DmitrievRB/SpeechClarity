"""Always-on-top non-focus-stealing Cyan overlay for call volume auto-leveling."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent, QWheelEvent

from speechclarity.core.call_auto_level import TrimUpdate
from speechclarity.ui.signal_lamp_widget import SignalLampWidget
from speechclarity.ui.theme import BG_CARD, BORDER, CYAN, DANGER, TEAL, TEXT, TEXT_MUTED

MANUAL_STEP_DB = 1.5
COLLAPSE_DELAY_MS = 5000

_PHASE_STATUS: dict[str, tuple[str, str]] = {
    "idle": ("Звонок завершён", TEXT_MUTED),
    "listening": ("Слушаю собеседника…", CYAN),
    "provisional": ("Подстраиваю громкость…", "#38bdf8"),
    "locked": ("Громкость подобрана", TEAL),
}
_LIMIT_LABELS: dict[str, str] = {
    "peak": "ограничено по пику",
    "noise": "ограничено по шуму",
    "range": "достигнут предел громкости",
}


def _level_to_bar(level_db: float | None, *, is_speech_now: bool) -> int:
    if level_db is None:
        return 35 if is_speech_now else 6
    pct = int(round((float(level_db) + 55.0) / 45.0 * 100.0))
    return max(4, min(100, pct))


def _format_tooltip(
    update: TrimUpdate | None,
    base_volume_db: float,
    *,
    detected_app: str | None = None,
) -> str:
    if update is None:
        return "Авторегулировка громкости звонка"
    status_txt, _ = _PHASE_STATUS.get(update.phase, ("Активно", CYAN))
    if update.message_key == "unrecognized":
        status_txt = "Речь не распознана — подправьте вручную"
    lines = []
    if detected_app:
        lines.append(f"Приложение: {detected_app}")
    lines.extend(
        [
            f"Статус: {status_txt}",
            f"Поправка звонка: {update.target_trim_db:+.1f} дБ",
            f"Базовая / итоговая: {base_volume_db:+.1f} / "
            f"{base_volume_db + update.target_trim_db:+.1f} дБ",
            f"Активной речи: {update.active_sec:.1f} с (уверенность {update.confidence:.0%})",
        ]
    )
    if update.active_level_db is not None:
        lines.append(f"Уровень собеседника: {update.active_level_db:.1f} дБ")
    if update.limit_reason in _LIMIT_LABELS:
        lines.append(f"Ограничение: {_LIMIT_LABELS[update.limit_reason]}")
    if update.user_override:
        lines.append("Зафиксировано вручную")
    return "\n".join(lines)


def _clamp_to_screen(pos: QPoint, width: int, height: int) -> QPoint:
    screen = qw.QApplication.screenAt(pos) or qw.QApplication.primaryScreen()
    if screen is None:
        return pos
    geo = screen.availableGeometry()
    x = max(geo.left(), min(geo.right() - max(width, 60), pos.x()))
    y = max(geo.top(), min(geo.bottom() - max(height, 40), pos.y()))
    return QPoint(x, y)


class CallAutoLevelOverlay(qw.QWidget):
    """Compact Cyan call overlay that never accepts focus and collapses to a pill."""

    adjust_requested = Signal(float)
    remeasure_requested = Signal()
    captions_requested = Signal()
    close_requested = Signal()
    enable_processing_requested = Signal()
    position_changed = Signal(int, int)
    collapsed_changed = Signal(bool)

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        flags = (
            Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(parent, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._collapsed = False
        self._hovered = False
        self._processing_enabled = True
        self._last_update: TrimUpdate | None = None
        self._base_volume_db = 0.0
        self._drag_offset: QPoint | None = None
        self._drag_moved = False

        self._collapse_timer = QTimer(self)
        self._collapse_timer.setSingleShot(True)
        self._collapse_timer.setInterval(COLLAPSE_DELAY_MS)
        self._collapse_timer.timeout.connect(self._on_collapse_timeout)

        self._build_ui()

    def _no_focus(self, widget: qw.QWidget) -> None:
        widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self._card = qw.QFrame()
        self._card.setStyleSheet(
            f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER}; "
            f"border-radius: 14px; }}"
        )
        card_layout = qw.QVBoxLayout(self._card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(8)
        root.addWidget(self._card)

        self.full_container = qw.QWidget()
        self.full_container.setStyleSheet("background: transparent;")
        full = qw.QVBoxLayout(self.full_container)
        full.setContentsMargins(0, 0, 0, 0)
        full.setSpacing(7)

        top = qw.QHBoxLayout()
        top.setSpacing(8)
        self.lamp = SignalLampWidget("", diameter=14, active_color=CYAN)
        self.lamp.setFixedSize(30, 30)
        top.addWidget(self.lamp)

        self.status_label = qw.QLabel("Слушаю собеседника…")
        self.status_label.setStyleSheet(f"color: {TEXT}; font-size: 12px; font-weight: 600;")
        top.addWidget(self.status_label, 1)

        self.close_button = qw.QPushButton("×")
        self.close_button.setFixedSize(24, 24)
        self.close_button.setStyleSheet(
            f"QPushButton {{ padding: 0; border: none; color: {TEXT_MUTED}; font-size: 15px; }}"
            f"QPushButton:hover {{ color: {TEXT}; background: rgba(51,65,85,0.5); }}"
        )
        self._no_focus(self.close_button)
        self.close_button.clicked.connect(self.close_requested.emit)
        top.addWidget(self.close_button)
        full.addLayout(top)

        self.speech_bar = qw.QProgressBar()
        self.speech_bar.setRange(0, 100)
        self.speech_bar.setValue(6)
        self.speech_bar.setTextVisible(False)
        self.speech_bar.setFixedHeight(5)
        full.addWidget(self.speech_bar)

        self.disabled_banner = qw.QWidget()
        banner = qw.QHBoxLayout(self.disabled_banner)
        banner.setContentsMargins(0, 2, 0, 2)
        banner.setSpacing(8)
        self.disabled_label = qw.QLabel("Обработка звука выключена")
        self.disabled_label.setStyleSheet(f"color: {DANGER}; font-size: 11px; font-weight: 600;")
        banner.addWidget(self.disabled_label, 1)
        self.enable_processing_button = qw.QPushButton("Включить обработку")
        self.enable_processing_button.setProperty("variant", "primary")
        self.enable_processing_button.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        self._no_focus(self.enable_processing_button)
        self.enable_processing_button.clicked.connect(self.enable_processing_requested.emit)
        banner.addWidget(self.enable_processing_button)
        self.disabled_banner.setVisible(False)
        full.addWidget(self.disabled_banner)

        ctrl = qw.QHBoxLayout()
        ctrl.setSpacing(6)
        self.quieter_button = qw.QPushButton("− Тише")
        self.quieter_button.setStyleSheet("padding: 4px 9px; font-size: 12px;")
        self._no_focus(self.quieter_button)
        self.quieter_button.clicked.connect(lambda: self.adjust_requested.emit(-MANUAL_STEP_DB))
        ctrl.addWidget(self.quieter_button)

        self.louder_button = qw.QPushButton("Громче +")
        self.louder_button.setStyleSheet("padding: 4px 9px; font-size: 12px;")
        self._no_focus(self.louder_button)
        self.louder_button.clicked.connect(lambda: self.adjust_requested.emit(MANUAL_STEP_DB))
        ctrl.addWidget(self.louder_button)

        self.trim_label = qw.QLabel("+0.0 дБ")
        self.trim_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: Consolas, monospace; font-size: 11px;"
        )
        ctrl.addWidget(self.trim_label)
        ctrl.addStretch(1)

        self.remeasure_button = qw.QPushButton("Перемерить")
        self.remeasure_button.setProperty("variant", "accent_outline")
        self.remeasure_button.setStyleSheet("padding: 4px 8px; font-size: 11px;")
        self._no_focus(self.remeasure_button)
        self.remeasure_button.clicked.connect(self.remeasure_requested.emit)
        ctrl.addWidget(self.remeasure_button)

        self.captions_button = qw.QPushButton("Субтитры")
        self.captions_button.setProperty("variant", "accent_outline")
        self.captions_button.setStyleSheet("padding: 4px 8px; font-size: 11px;")
        self.captions_button.setToolTip("Живые субтитры Windows (Win+Ctrl+L)")
        self._no_focus(self.captions_button)
        self.captions_button.clicked.connect(self.captions_requested.emit)
        ctrl.addWidget(self.captions_button)
        full.addLayout(ctrl)

        self.pill_container = qw.QWidget()
        self.pill_container.setStyleSheet("background: transparent;")
        pill = qw.QHBoxLayout(self.pill_container)
        pill.setContentsMargins(2, 0, 2, 0)
        pill.setSpacing(6)
        self.pill_lamp = SignalLampWidget("", diameter=10, active_color=TEAL)
        self.pill_lamp.setFixedSize(22, 22)
        pill.addWidget(self.pill_lamp)
        self.pill_trim_label = qw.QLabel("+0.0 дБ")
        self.pill_trim_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: Consolas, monospace; font-size: 11px;"
        )
        pill.addWidget(self.pill_trim_label)
        self.pill_expand_button = qw.QPushButton("Развернуть")
        self.pill_expand_button.setProperty("variant", "quiet")
        self.pill_expand_button.setStyleSheet(f"color: {CYAN}; font-size: 11px; padding: 2px 6px;")
        self._no_focus(self.pill_expand_button)
        self.pill_expand_button.clicked.connect(lambda: self.set_collapsed(False))
        pill.addWidget(self.pill_expand_button)
        self.pill_container.setVisible(False)

        card_layout.addWidget(self.full_container)
        card_layout.addWidget(self.pill_container)
        self.full_container.setMinimumWidth(410)
        self.adjustSize()

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    def apply_update(
        self,
        update: TrimUpdate,
        *,
        base_volume_db: float = 0.0,
        processing_enabled: bool = True,
        detected_app: str | None = None,
    ) -> None:
        self._last_update = update
        self._base_volume_db = float(base_volume_db)
        self.set_processing_enabled(processing_enabled)

        status_txt, color = _PHASE_STATUS.get(update.phase, ("Активно", CYAN))
        if (
            update.phase == "listening"
            and update.active_sec <= 0.0
            and update.message_key is None
        ):
            status_txt = "Жду голос собеседника..."
        if update.message_key == "unrecognized":
            status_txt, color = "Речь не распознана — подправьте вручную", DANGER
        if not processing_enabled:
            color = DANGER
        self.status_label.setText(status_txt)
        self.lamp.set_active_color(color)
        self.lamp.set_lit(
            processing_enabled and (update.is_speech_now or update.phase != "idle")
        )
        self.pill_lamp.set_active_color(color)
        self.pill_lamp.set_lit(processing_enabled and update.phase == "locked")

        trim_txt = f"{update.target_trim_db:+.1f} дБ"
        self.trim_label.setText(trim_txt)
        self.pill_trim_label.setText(trim_txt)
        self.speech_bar.setValue(
            _level_to_bar(update.active_level_db, is_speech_now=update.is_speech_now)
            if processing_enabled
            else 0
        )
        tip = _format_tooltip(update, self._base_volume_db, detected_app=detected_app)
        self.trim_label.setToolTip(tip)
        self.pill_trim_label.setToolTip(tip)
        self.setToolTip(tip)

        if update.phase == "locked" and processing_enabled:
            if not self._collapsed and not self._is_hovered():
                if not self._collapse_timer.isActive():
                    self._collapse_timer.start()
        else:
            self._collapse_timer.stop()
            if self._collapsed:
                self.set_collapsed(False)

    def set_processing_enabled(self, enabled: bool) -> None:
        self._processing_enabled = bool(enabled)
        self.disabled_banner.setVisible(not self._processing_enabled)
        self.quieter_button.setEnabled(self._processing_enabled)
        self.louder_button.setEnabled(self._processing_enabled)
        self.remeasure_button.setEnabled(self._processing_enabled)
        if not self._processing_enabled:
            self._collapse_timer.stop()
            if self._collapsed:
                self.set_collapsed(False)
        self.adjustSize()

    def set_collapsed(self, collapsed: bool) -> None:
        target = bool(collapsed)
        if target == self._collapsed:
            return
        self._collapsed = target
        self.full_container.setVisible(not target)
        self.pill_container.setVisible(target)
        if target:
            self._collapse_timer.stop()
        elif (
            self._last_update is not None
            and self._last_update.phase == "locked"
            and self._processing_enabled
            and not self._is_hovered()
        ):
            self._collapse_timer.start()
        self.adjustSize()
        self.collapsed_changed.emit(target)

    def restore_position(self, pos: tuple[int, int] | None) -> None:
        self.adjustSize()
        if pos is not None:
            target = _clamp_to_screen(QPoint(int(pos[0]), int(pos[1])), self.width(), self.height())
            self.move(target)
            return
        screen = qw.QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            self.move(geo.right() - self.width() - 24, geo.top() + 24)

    def _is_hovered(self) -> bool:
        return self._hovered or self.underMouse()

    def _on_collapse_timeout(self) -> None:
        if (
            self._last_update is not None
            and self._last_update.phase == "locked"
            and self._processing_enabled
            and not self._is_hovered()
        ):
            self.set_collapsed(True)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self._collapse_timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        if (
            not self._collapsed
            and self._last_update is not None
            and self._last_update.phase == "locked"
            and self._processing_enabled
        ):
            self._collapse_timer.start()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if not self._processing_enabled:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.adjust_requested.emit(MANUAL_STEP_DB)
            event.accept()
        elif delta < 0:
            self.adjust_requested.emit(-MANUAL_STEP_DB)
            event.accept()
        else:
            event.ignore()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self._drag_moved = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            target = event.globalPosition().toPoint() - self._drag_offset
            self.move(target)
            self._drag_moved = True
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            moved = self._drag_moved
            self._drag_offset = None
            self._drag_moved = False
            if moved:
                pos = self.pos()
                self.position_changed.emit(int(pos.x()), int(pos.y()))
            elif self._collapsed:
                self.set_collapsed(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)
