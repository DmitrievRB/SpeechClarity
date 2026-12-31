"""Details & settings screen (Before/After preview, output device, L/R test, reset)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.devices import StreamDeviceInfo, clean_device_label
from speechclarity.config import DEFAULT_HEADPHONES_MODEL, SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.call_level import WatchedCallApp
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui import texts
from speechclarity.ui.audio_helpers import build_channel_check_audio
from speechclarity.ui.audiogram_entry_card import AudiogramEntryCard
from speechclarity.ui.call_settings_card import CallSettingsCard
from speechclarity.ui.preview_bar_widget import PreviewBarWidget
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class DetailsView(qw.QWidget):
    """Secondary settings screen with explicit '← Назад' button and zero export clutter."""

    back_requested = Signal()
    open_setup_wizard_requested = Signal()
    headphones_changed = Signal(str)
    output_device_changed = Signal(object, object)
    refresh_devices_requested = Signal()
    autostart_toggled = Signal(bool)
    reset_requested = Signal()
    reset_call_learning_requested = Signal()
    call_hotkey_changed = Signal(str)
    call_logging_toggled = Signal(bool)
    call_auto_detect_toggled = Signal(bool)
    add_watched_app_requested = Signal(str, str)
    remove_watched_app_requested = Signal(str)
    watched_app_flow_changed = Signal(str, str)
    refresh_audio_apps_requested = Signal()
    open_call_logs_requested = Signal()
    audiogram_applied = Signal(object, object)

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
        outer_root = qw.QVBoxLayout(self)
        outer_root.setContentsMargins(0, 0, 0, 0)
        scroll = qw.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(qw.QFrame.Shape.NoFrame)
        outer_root.addWidget(scroll)

        page = qw.QWidget()
        outer = qw.QVBoxLayout(page)
        outer.setContentsMargins(24, 20, 24, 24)
        outer.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        scroll.setWidget(page)

        container = qw.QWidget()
        container.setMaximumWidth(660)
        root = qw.QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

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

        out_lbl = qw.QLabel("Устройство вывода (физические наушники)")
        out_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        audio_layout.addWidget(out_lbl)

        out_row = qw.QHBoxLayout()
        self.output_device_combo = qw.QComboBox()
        self.output_device_combo.addItem("Автовыбор (безопасный выход)", (None, None))
        self.output_device_combo.currentIndexChanged.connect(self._on_output_device_selected)
        out_row.addWidget(self.output_device_combo, 1)

        self.refresh_devices_button = qw.QPushButton("Обновить")
        self.refresh_devices_button.setProperty("variant", "quiet")
        self.refresh_devices_button.clicked.connect(self.refresh_devices_requested.emit)
        out_row.addWidget(self.refresh_devices_button)

        self.test_lr_button = qw.QPushButton("Проверить L / R")
        self.test_lr_button.setProperty("variant", "accent_outline")
        self.test_lr_button.clicked.connect(self.play_lr_check)
        out_row.addWidget(self.test_lr_button)
        audio_layout.addLayout(out_row)

        self.lr_status_label = qw.QLabel("")
        self.lr_status_label.setStyleSheet(f"color: {CYAN}; font-size: 11px;")
        self.lr_status_label.setVisible(False)
        audio_layout.addWidget(self.lr_status_label)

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

        self.setup_wizard_button = qw.QPushButton("Запустить мастер подключения (3 шага)")
        self.setup_wizard_button.setProperty("variant", "accent_outline")
        self.setup_wizard_button.clicked.connect(self.open_setup_wizard_requested.emit)
        audio_layout.addWidget(self.setup_wizard_button)
        root.addWidget(audio_card)

        self.call_card = CallSettingsCard(self)
        self.call_hotkey_combo = self.call_card.call_hotkey_combo
        self.call_hotkey_label = self.call_card.call_hotkey_label
        self.call_learning_status_label = self.call_card.call_learning_status_label
        self.reset_call_learning_button = self.call_card.reset_call_learning_button
        self.call_logging_checkbox = self.call_card.call_logging_checkbox
        self.auto_detect_checkbox = self.call_card.auto_detect_checkbox
        self.watched_apps_widget = self.call_card.watched_apps_widget
        self.open_call_logs_button = self.call_card.open_call_logs_button
        self.call_card.call_hotkey_changed.connect(self.call_hotkey_changed.emit)
        self.call_card.reset_call_learning_requested.connect(self.reset_call_learning_requested.emit)
        self.call_card.call_logging_toggled.connect(self.call_logging_toggled.emit)
        self.call_card.auto_detect_toggled.connect(self.call_auto_detect_toggled.emit)
        self.call_card.add_watched_app_requested.connect(self.add_watched_app_requested.emit)
        self.call_card.remove_watched_app_requested.connect(self.remove_watched_app_requested.emit)
        self.call_card.watched_app_flow_changed.connect(self.watched_app_flow_changed.emit)
        self.call_card.refresh_audio_apps_requested.connect(
            self.refresh_audio_apps_requested.emit
        )
        self.call_card.open_call_logs_requested.connect(self.open_call_logs_requested.emit)
        root.addWidget(self.call_card)

        self.audiogram_card = AudiogramEntryCard(self)
        self.audiogram_card.audiogram_applied.connect(self.audiogram_applied.emit)
        root.addWidget(self.audiogram_card)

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
        clean = model.strip() or DEFAULT_HEADPHONES_MODEL
        if self.headphones_combo.currentText() == clean:
            return
        self.headphones_combo.blockSignals(True)
        self.headphones_combo.setCurrentText(clean)
        self.headphones_combo.blockSignals(False)

    def set_output_devices(
        self,
        devices: list[StreamDeviceInfo],
        selected_name: str | None,
        selected_hostapi: str | None = None,
    ) -> None:
        self.output_device_combo.blockSignals(True)
        self.output_device_combo.clear()
        self.output_device_combo.addItem("Автовыбор (безопасный выход)", (None, None))
        matched_idx = 0
        for dev in devices:
            api_tag = dev.hostapi_name.replace("Windows ", "") if dev.hostapi_name else ""
            label = f"{clean_device_label(dev.name)} ({api_tag})" if api_tag else dev.name
            self.output_device_combo.addItem(label, (dev.name, dev.hostapi_name or None))
            if selected_name and dev.name.lower() == selected_name.lower():
                matched_idx = self.output_device_combo.count() - 1
        if selected_name and matched_idx == 0:
            self.output_device_combo.addItem(
                f"{clean_device_label(selected_name)} (отключено)",
                (selected_name, selected_hostapi),
            )
            matched_idx = self.output_device_combo.count() - 1
        self.output_device_combo.setCurrentIndex(matched_idx)
        self.output_device_combo.blockSignals(False)

    def play_lr_check(self) -> bool:
        sr = self.repository.sample_rate_hz if self.repository is not None else SAMPLE_RATE_HZ
        left = build_channel_check_audio("left", self.repository, sample_rate_hz=sr)
        right = build_channel_check_audio("right", self.repository, sample_rate_hz=sr)
        gap = np.zeros((max(1, int(round(0.25 * sr))), 2), dtype=np.float32)
        combined = np.vstack((left, gap, right))
        self.audio_backend.stop()
        self.audio_backend.play(combined, sample_rate_hz=sr, blocking=False)
        self.lr_status_label.setText("Проверка каналов: Левый → Правый")
        self.lr_status_label.setVisible(True)
        return True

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
        auto_detect_enabled: bool | None = None,
        watched_apps: Sequence[WatchedCallApp] | None = None,
        available_audio_apps: Sequence[str] | None = None,
    ) -> None:
        self.call_card.set_status(
            hotkey_label,
            learning_text,
            can_reset=can_reset,
            logging_enabled=logging_enabled,
            auto_detect_enabled=auto_detect_enabled,
            watched_apps=watched_apps,
            available_audio_apps=available_audio_apps,
        )

    def stop_preview(self) -> None:
        self.preview_bar.stop()

    def refresh_preview_if_active(self) -> None:
        self.preview_bar.refresh_if_active()

    def _on_output_device_selected(self, index: int) -> None:
        data = self.output_device_combo.itemData(index)
        if isinstance(data, tuple) and len(data) == 2:
            self.output_device_changed.emit(data[0], data[1])
        else:
            self.output_device_changed.emit(None, None)

    def _on_back_clicked(self) -> None:
        self.stop_preview()
        self.back_requested.emit()
