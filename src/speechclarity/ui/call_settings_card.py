"""Call auto-level settings card extracted from DetailsView."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Signal

from speechclarity.domain.call_level import WatchedCallApp
from speechclarity.ui.call_apps_widget import WatchedCallAppsWidget
from speechclarity.ui.hotkey import HOTKEY_PRESETS
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class CallSettingsCard(qw.QFrame):
    """Settings card for call auto-level hotkey, adaptive learning reset, and logging."""

    call_hotkey_changed = Signal(str)
    reset_call_learning_requested = Signal()
    call_logging_toggled = Signal(bool)
    auto_detect_toggled = Signal(bool)
    add_watched_app_requested = Signal(str, str)
    remove_watched_app_requested = Signal(str)
    watched_app_flow_changed = Signal(str, str)
    refresh_audio_apps_requested = Signal()
    open_call_logs_requested = Signal()

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        layout = qw.QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(8)

        title = qw.QLabel("АВТОРЕГУЛИРОВКА ЗВОНКА")
        title.setStyleSheet(
            f"color: {CYAN}; font-size: 12px; font-weight: 700; letter-spacing: 1px;"
        )
        layout.addWidget(title)

        hk_row = qw.QHBoxLayout()
        hk_lbl = qw.QLabel("Горячая клавиша:")
        hk_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        hk_row.addWidget(hk_lbl)
        hk_row.addStretch(1)
        self.call_hotkey_combo = qw.QComboBox()
        self.call_hotkey_combo.addItems([spec.label for spec in HOTKEY_PRESETS])
        self.call_hotkey_combo.currentTextChanged.connect(self.call_hotkey_changed.emit)
        hk_row.addWidget(self.call_hotkey_combo)
        layout.addLayout(hk_row)

        self.call_hotkey_label = qw.QLabel("")
        self.call_hotkey_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        self.call_hotkey_label.setVisible(False)
        layout.addWidget(self.call_hotkey_label)

        learn_row = qw.QHBoxLayout()
        self.call_learning_status_label = qw.QLabel(
            "Обучение: пока нет данных (подстраивается после ручных правок)"
        )
        self.call_learning_status_label.setWordWrap(True)
        self.call_learning_status_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        learn_row.addWidget(self.call_learning_status_label, 1)

        self.reset_call_learning_button = qw.QPushButton("Сбросить обучение")
        self.reset_call_learning_button.setProperty("variant", "danger_quiet")
        self.reset_call_learning_button.clicked.connect(self.reset_call_learning_requested.emit)
        learn_row.addWidget(self.reset_call_learning_button)
        layout.addLayout(learn_row)

        log_row = qw.QHBoxLayout()
        self.call_logging_checkbox = qw.QCheckBox("Записывать диагностический лог звонков")
        self.call_logging_checkbox.setChecked(True)
        self.call_logging_checkbox.toggled.connect(self.call_logging_toggled.emit)
        log_row.addWidget(self.call_logging_checkbox, 1)

        self.open_call_logs_button = qw.QPushButton("Папка логов")
        self.open_call_logs_button.setProperty("variant", "quiet")
        self.open_call_logs_button.clicked.connect(self.open_call_logs_requested.emit)
        log_row.addWidget(self.open_call_logs_button)
        layout.addLayout(log_row)

        self.auto_detect_checkbox = qw.QCheckBox(
            "Автоопределение звонка по аудиопотоку выбранных приложений"
        )
        self.auto_detect_checkbox.setChecked(True)
        self.auto_detect_checkbox.toggled.connect(self.auto_detect_toggled.emit)
        layout.addWidget(self.auto_detect_checkbox)

        self.watched_apps_widget = WatchedCallAppsWidget(self)
        self.watched_apps_widget.add_app_requested.connect(self.add_watched_app_requested.emit)
        self.watched_apps_widget.remove_app_requested.connect(
            self.remove_watched_app_requested.emit
        )
        self.watched_apps_widget.flow_changed.connect(self.watched_app_flow_changed.emit)
        self.watched_apps_widget.refresh_audio_apps_requested.connect(
            self.refresh_audio_apps_requested.emit
        )
        layout.addWidget(self.watched_apps_widget)

    def set_status(
        self,
        hotkey_label: str,
        learning_text: str,
        *,
        can_reset: bool = True,
        logging_enabled: bool | None = None,
        auto_detect_enabled: bool | None = None,
        watched_apps: Sequence[WatchedCallApp] | None = None,
        available_audio_apps: Sequence[str] | None = None,
    ) -> None:
        idx = self.call_hotkey_combo.findText(hotkey_label)
        if idx >= 0:
            self.call_hotkey_combo.blockSignals(True)
            self.call_hotkey_combo.setCurrentIndex(idx)
            self.call_hotkey_combo.blockSignals(False)
            self.call_hotkey_label.setText("")
            self.call_hotkey_label.setVisible(False)
        else:
            self.call_hotkey_label.setText(f"Активна запасная клавиша: {hotkey_label}")
            self.call_hotkey_label.setVisible(True)
        self.call_learning_status_label.setText(learning_text)
        self.reset_call_learning_button.setEnabled(bool(can_reset))
        if logging_enabled is not None:
            self.call_logging_checkbox.blockSignals(True)
            self.call_logging_checkbox.setChecked(bool(logging_enabled))
            self.call_logging_checkbox.blockSignals(False)
        if auto_detect_enabled is not None:
            self.auto_detect_checkbox.blockSignals(True)
            self.auto_detect_checkbox.setChecked(bool(auto_detect_enabled))
            self.auto_detect_checkbox.blockSignals(False)
            self.watched_apps_widget.set_controls_enabled(bool(auto_detect_enabled))
        if watched_apps is not None:
            self.watched_apps_widget.set_watched_apps(watched_apps)
        if available_audio_apps is not None:
            self.watched_apps_widget.set_available_audio_apps(available_audio_apps)
