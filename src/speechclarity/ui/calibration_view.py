"""Simplified preparation and L/R headphone check view."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Signal

from speechclarity.audio.backend import AudioBackend, AudioDeviceInfo
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import EarChannel, SessionSettings
from speechclarity.ui import texts
from speechclarity.ui.audio_helpers import build_channel_check_audio


class CalibrationView(qw.QWidget):
    """Minimal start screen: checklist, L/R headphone check, and Start button."""

    start_test_requested = Signal(object)

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self.checklist_boxes: list[qw.QCheckBox] = []
        self._build_ui()
        self.refresh_devices()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(14)

        disclaimer = qw.QLabel(texts.DISCLAIMER_TEXT)
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet(
            "background-color: #2b2b30; color: #f3d27a; padding: 10px; border-radius: 6px;"
        )
        root.addWidget(disclaimer)
        root.addWidget(self._build_checklist_group())
        root.addWidget(self._build_audio_group())
        root.addStretch(1)

        self.start_button = qw.QPushButton("Начать проверку слуха")
        self.start_button.setMinimumHeight(56)
        self.start_button.setStyleSheet(
            "font-size: 18px; font-weight: bold; background-color: #2563eb; color: #ffffff;"
        )
        self.start_button.clicked.connect(self._emit_start_test)
        root.addWidget(self.start_button)
        self._update_checklist_status()

    def _build_checklist_group(self) -> qw.QGroupBox:
        group = qw.QGroupBox("1. Чек-лист подготовки")
        layout = qw.QVBoxLayout(group)
        layout.setSpacing(8)
        for item_text in texts.PREPARATION_CHECKLIST:
            cb = qw.QCheckBox(item_text)
            cb.stateChanged.connect(self._update_checklist_status)
            self.checklist_boxes.append(cb)
            layout.addWidget(cb)
        self.checklist_status_label = qw.QLabel()
        layout.addWidget(self.checklist_status_label)
        return group

    def _build_audio_group(self) -> qw.QGroupBox:
        group = qw.QGroupBox("2. Наушники и проверка звука")
        layout = qw.QVBoxLayout(group)
        layout.setSpacing(10)

        form = qw.QFormLayout()
        self.headphones_edit = qw.QLineEdit("Walker WBT-83")
        form.addRow("Модель наушников:", self.headphones_edit)
        self.device_combo = qw.QComboBox()
        form.addRow("Аудиоустройство:", self.device_combo)
        layout.addLayout(form)

        hint_lbl = qw.QLabel(texts.CHANNEL_CHECK_HINT)
        hint_lbl.setWordWrap(True)
        layout.addWidget(hint_lbl)

        btn_row = qw.QHBoxLayout()
        self.test_left_button = qw.QPushButton("Левое ухо (L)")
        self.test_right_button = qw.QPushButton("Правое ухо (R)")
        self.stop_audio_button = qw.QPushButton("Стоп")
        for btn in (self.test_left_button, self.test_right_button, self.stop_audio_button):
            btn.setMinimumHeight(48)
            btn.setStyleSheet("font-size: 15px;")
        self.test_left_button.clicked.connect(lambda: self.play_channel_check("left"))
        self.test_right_button.clicked.connect(lambda: self.play_channel_check("right"))
        self.stop_audio_button.clicked.connect(self.audio_backend.stop)

        btn_row.addWidget(self.test_left_button, 1)
        btn_row.addWidget(self.test_right_button, 1)
        btn_row.addWidget(self.stop_audio_button)
        layout.addLayout(btn_row)

        self.audio_status_label = qw.QLabel("Нажмите «Левое ухо (L)» или «Правое ухо (R)».")
        layout.addWidget(self.audio_status_label)
        return group

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def refresh_devices(self) -> None:
        self.device_combo.clear()
        try:
            devices: list[AudioDeviceInfo] = self.audio_backend.list_output_devices()
        except Exception:
            devices = []
        if not devices:
            self.device_combo.addItem("Устройство по умолчанию", None)
            return
        for dev in devices:
            self.device_combo.addItem(f"{dev.name} ({int(dev.default_sample_rate)} Гц)", dev.index)

    def selected_device_index(self) -> int | None:
        data = self.device_combo.currentData()
        return int(data) if isinstance(data, int) else None

    def build_settings(self) -> SessionSettings:
        return SessionSettings(
            headphones_model=self.headphones_edit.text().strip() or "Walker WBT-83",
            ear_mode="separate",
            telephone_filter_300_3400hz=False,
            separate_voice_staircases=False,
        )

    def play_channel_check(self, ear: EarChannel) -> None:
        self.audio_backend.stop()
        sr = self.repository.sample_rate_hz if self.repository is not None else SAMPLE_RATE_HZ
        self.audio_backend.play(
            build_channel_check_audio(ear, self.repository),
            sample_rate_hz=sr,
            blocking=False,
        )
        side = "левом" if ear == "left" else "правом"
        self.audio_status_label.setText(f"Звучит проверочный сигнал строго в {side} ухе.")

    def _update_checklist_status(self) -> None:
        checked = sum(1 for cb in self.checklist_boxes if cb.isChecked())
        self.checklist_status_label.setText(
            f"Отмечено пунктов подготовки: {checked} из {len(self.checklist_boxes)}."
        )

    def _emit_start_test(self) -> None:
        self.audio_backend.stop()
        self.start_test_requested.emit(self.build_settings())
