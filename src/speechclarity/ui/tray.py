"""System tray icon and menu controller for SpeechClarity."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget

from speechclarity.ui.theme import CYAN_STRONG


def make_tray_icon(enabled: bool) -> QIcon:
    """Render compact circular SC icon colored by processing state."""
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


class TrayController:
    """Owns the QSystemTrayIcon and keeps its actions synced with app state."""

    def __init__(
        self,
        parent: QWidget,
        *,
        on_open: Callable[[], None],
        on_toggle_processing: Callable[[bool], None],
        on_toggle_call: Callable[[], None],
        on_toggle_autostart: Callable[[bool], None],
        on_quit: Callable[[], None],
        on_emergency_restore: Callable[[], None] | None = None,
        autostart_enabled: bool,
        hotkey_label: str,
    ) -> None:
        self._parent = parent
        self._notified = False

        menu = QMenu(parent)
        open_action = QAction("Открыть окно", parent)
        open_action.triggered.connect(on_open)
        menu.addAction(open_action)

        self.toggle_action = QAction("Обработка звука (Вкл/Выкл)", parent)
        self.toggle_action.setCheckable(True)
        self.toggle_action.triggered.connect(on_toggle_processing)
        menu.addAction(self.toggle_action)

        self.call_action = QAction(f"Звонок ({hotkey_label})", parent)
        self.call_action.setCheckable(True)
        self.call_action.triggered.connect(on_toggle_call)
        menu.addAction(self.call_action)

        self.autostart_action = QAction("Запускать с Windows (в трее)", parent)
        self.autostart_action.setCheckable(True)
        self.autostart_action.setChecked(autostart_enabled)
        self.autostart_action.triggered.connect(on_toggle_autostart)
        menu.addAction(self.autostart_action)
        menu.addSeparator()

        self.emergency_action = QAction("Аварийно: вернуть звук напрямую", parent)
        if on_emergency_restore is not None:
            self.emergency_action.triggered.connect(on_emergency_restore)
        menu.addAction(self.emergency_action)
        menu.addSeparator()

        quit_action = QAction("Выход", parent)
        quit_action.triggered.connect(on_quit)
        menu.addAction(quit_action)

        self.icon = QSystemTrayIcon(parent)
        self.icon.setContextMenu(menu)
        self.icon.activated.connect(
            lambda reason: on_open()
            if reason
            in (
                QSystemTrayIcon.ActivationReason.Trigger,
                QSystemTrayIcon.ActivationReason.DoubleClick,
            )
            else None
        )
        self.icon.show()

    def sync(
        self,
        *,
        enabled: bool,
        call_active: bool,
        hotkey_label: str,
    ) -> QIcon:
        """Refresh tray icon, tooltip, and menu checkmarks."""
        app_icon = make_tray_icon(enabled)
        self.icon.setIcon(app_icon)
        state_txt = "Вкл" if enabled else "Выкл"
        self.icon.setToolTip(f"SpeechClarity — обработка: {state_txt}")

        self.toggle_action.blockSignals(True)
        self.toggle_action.setChecked(enabled)
        self.toggle_action.blockSignals(False)

        self.call_action.blockSignals(True)
        self.call_action.setText(f"Звонок ({hotkey_label})")
        self.call_action.setChecked(call_active)
        self.call_action.blockSignals(False)
        return app_icon

    def set_autostart_checked(self, checked: bool) -> None:
        self.autostart_action.blockSignals(True)
        self.autostart_action.setChecked(bool(checked))
        self.autostart_action.blockSignals(False)

    def notify_minimized_once(self) -> None:
        if not self._notified and self.icon.isVisible():
            self._notified = True
            self.notify_message(
                "SpeechClarity работает в фоне",
                "Обработка звука продолжается. Нажмите на иконку в трее, "
                "чтобы открыть окно или выйти.",
            )

    def notify_device_disconnected(self, device_name: str) -> None:
        self.notify_message(
            "Наушники отключены",
            f"Устройство «{device_name}» пропало. Поток автоматически восстановится.",
            icon=QSystemTrayIcon.MessageIcon.Warning,
        )

    def notify_device_reconnected(self, device_name: str) -> None:
        self.notify_message(
            "Наушники подключены",
            f"Живой звук автоматически восстановлен на «{device_name}».",
        )

    def notify_message(
        self,
        title: str,
        message: str,
        *,
        icon: QSystemTrayIcon.MessageIcon = QSystemTrayIcon.MessageIcon.Information,
        msecs: int = 3000,
    ) -> None:
        if self.icon.isVisible():
            self.icon.showMessage(title, message, icon, msecs)

    def hide(self) -> None:
        self.icon.hide()
