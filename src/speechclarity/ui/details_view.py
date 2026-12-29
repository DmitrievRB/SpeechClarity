"""Details & settings screen (Before/After preview, headphones, autostart, reset)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui import texts
from speechclarity.ui.hotkey import HOTKEY_PRESETS
from speechclarity.ui.preview_bar_widget import PreviewBarWidget
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class DetailsView(qw.QWidget):
    """Secondary settings screen with explicit '← Назад' button and zero export clutter."""

    back_requested = Signal()
    headphones_changed = Signal(str)
    autostart_toggled = Signal(bool)
    reset_requested = Signal()
    reset_call_learning_requested = Signal()
    call_hotkey_changed = Signal(str)
    call_logging_toggled = Signal(bool)
    open_call_logs_requested = Signal()

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        settings_provider: Callable[[], SoundEnhancerSettings],
        *,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self._settings_provider = settings_provider
        self._build_ui()

    def _build_ui(self) -> None:
        outer = qw.QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 24)
        outer.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        container = qw.QWidget()
        container.setMaximumWidth(640)
        root = qw.QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)

        header = qw.QHBoxLayout()
        self.back_button = qw.QPushButton("← Назад")
        self.back_button.clicked.connect(self._on_back_clicked)
        header.addWidget(self.back_button)
        header.addStretch(1)

        title = qw.QLabel("Подробности и настройки")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        header.addWidget(title)
        header.addStretch(1)
        spacer = qw.QWidget()
        spacer.setFixedWidth(92)
        header.addWidget(spacer)
        root.addLayout(header)

        self.preview_bar = PreviewBarWidget(
            self.repository, self.audio_backend, self._settings_provider
        )
        root.addWidget(self.preview_bar)

        audio_card = qw.QFrame()
        audio_card.setProperty("card", True)
        audio_layout = qw.QVBoxLayout(audio_card)
        audio_layout.setContentsMargins(18, 16, 18, 16)
        audio_layout.setSpacing(10)

        audio_title = qw.QLabel("АУДИО И НАУШНИКИ")
        audio_title.setStyleSheet(
            f"color: {CYAN}; font-size: 12px; font-weight: 700; letter-spacing: 1px;"
        )
        audio_layout.addWidget(audio_title)

        hp_lbl = qw.QLabel("Модель наушников")
        hp_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        audio_layout.addWidget(hp_lbl)

        self.headphones_combo = qw.QComboBox()
        self.headphones_combo.setEditable(True)
        self.headphones_combo.addItems(texts.HEADPHONE_PRESETS)
        self.headphones_combo.currentTextChanged.connect(self.headphones_changed.emit)
        audio_layout.addWidget(self.headphones_combo)

        status_row = qw.QHBoxLayout()
        vc_lbl = qw.QLabel("Состояние потока:")
        vc_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        status_row.addWidget(vc_lbl)
        self.stream_status_label = qw.QLabel("")
        self.stream_status_label.setWordWrap(True)
        self.stream_status_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        status_row.addWidget(self.stream_status_label, 1)
        audio_layout.addLayout(status_row)
        root.addWidget(audio_card)

        call_card = qw.QFrame()
        call_card.setProperty("card", True)
        call_layout = qw.QVBoxLayout(call_card)
        call_layout.setContentsMargins(18, 14, 18, 14)
        call_layout.setSpacing(8)

        call_title = qw.QLabel("АВТОРЕГУЛИРОВКА ЗВОНКА")
        call_title.setStyleSheet(
            f"color: {CYAN}; font-size: 12px; font-weight: 700; letter-spacing: 1px;"
        )
        call_layout.addWidget(call_title)

        hk_row = qw.QHBoxLayout()
        hk_lbl = qw.QLabel("Горячая клавиша:")
        hk_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        hk_row.addWidget(hk_lbl)
        hk_row.addStretch(1)
        self.call_hotkey_combo = qw.QComboBox()
        self.call_hotkey_combo.addItems([spec.label for spec in HOTKEY_PRESETS])
        self.call_hotkey_combo.currentTextChanged.connect(self.call_hotkey_changed.emit)
        hk_row.addWidget(self.call_hotkey_combo)
        call_layout.addLayout(hk_row)

        self.call_hotkey_label = qw.QLabel("")
        self.call_hotkey_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        self.call_hotkey_label.setVisible(False)
        call_layout.addWidget(self.call_hotkey_label)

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
        call_layout.addLayout(learn_row)

        log_row = qw.QHBoxLayout()
        self.call_logging_checkbox = qw.QCheckBox("Записывать диагностический лог звонков")
        self.call_logging_checkbox.setChecked(True)
        self.call_logging_checkbox.toggled.connect(self.call_logging_toggled.emit)
        log_row.addWidget(self.call_logging_checkbox, 1)

        self.open_call_logs_button = qw.QPushButton("Папка логов")
        self.open_call_logs_button.setProperty("variant", "quiet")
        self.open_call_logs_button.clicked.connect(self.open_call_logs_requested.emit)
        log_row.addWidget(self.open_call_logs_button)
        call_layout.addLayout(log_row)
        root.addWidget(call_card)

        sys_card = qw.QFrame()
        sys_card.setProperty("card", True)
        sys_layout = qw.QHBoxLayout(sys_card)
        sys_layout.setContentsMargins(18, 14, 18, 14)

        self.autostart_checkbox = qw.QCheckBox("Запускать вместе с Windows")
        self.autostart_checkbox.toggled.connect(self.autostart_toggled.emit)
        sys_layout.addWidget(self.autostart_checkbox)
        sys_layout.addStretch(1)

        self.reset_button = qw.QPushButton("Сбросить настройки в 0")
        self.reset_button.setProperty("variant", "danger_quiet")
        self.reset_button.clicked.connect(self.reset_requested.emit)
        sys_layout.addWidget(self.reset_button)
        root.addWidget(sys_card)

        outer.addWidget(container)
        outer.addStretch(1)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        self.preview_bar.set_repository(repository)

    def set_headphones_model(self, model: str) -> None:
        clean = model.strip() or "Walker WBT-83"
        if self.headphones_combo.currentText() == clean:
            return
        self.headphones_combo.blockSignals(True)
        self.headphones_combo.setCurrentText(clean)
        self.headphones_combo.blockSignals(False)

    def set_stream_status(self, text: str, color: str) -> None:
        self.stream_status_label.setText(text)
        self.stream_status_label.setStyleSheet(
            f"color: {color}; font-size: 12px; font-weight: 600;"
        )

    def set_autostart_checked(self, checked: bool) -> None:
        self.autostart_checkbox.blockSignals(True)
        self.autostart_checkbox.setChecked(bool(checked))
        self.autostart_checkbox.blockSignals(False)

    def set_call_level_status(
        self,
        hotkey_label: str,
        learning_text: str,
        *,
        can_reset: bool = True,
        logging_enabled: bool | None = None,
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

    def stop_preview(self) -> None:
        self.preview_bar.stop()

    def refresh_preview_if_active(self) -> None:
        self.preview_bar.refresh_if_active()

    def _on_back_clicked(self) -> None:
        self.stop_preview()
        self.back_requested.emit()
