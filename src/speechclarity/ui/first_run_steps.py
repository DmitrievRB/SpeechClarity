"""UI step pages for the 3-step first-run connection wizard."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Signal

from speechclarity.ui import texts
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class VbCableStepPage(qw.QWidget):
    """Step 1: VB-Cable setup instructions and verification button."""

    check_requested = Signal()
    open_sound_settings_requested = Signal()
    skip_requested = Signal()
    next_requested = Signal()

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        lay = qw.QVBoxLayout(self)
        lay.setSpacing(12)

        title = qw.QLabel("Шаг 1. Проверка виртуального кабеля (VB-Cable)")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        lay.addWidget(title)

        hint = qw.QLabel(
            "SpeechClarity перехватывает звук через виртуальный кабель VB-Cable:\n"
            "1. Установите бесплатный драйвер VB-Audio Virtual Cable.\n"
            "2. В параметрах звука Windows выберите вывод по умолчанию «CABLE Input»."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px;")
        lay.addWidget(hint)

        btns = qw.QHBoxLayout()
        self.check_vbcable_button = qw.QPushButton("Проверить VB-Cable")
        self.check_vbcable_button.setProperty("variant", "primary")
        self.check_vbcable_button.clicked.connect(self.check_requested.emit)
        btns.addWidget(self.check_vbcable_button)

        self.open_sound_settings_button = qw.QPushButton("Открыть параметры звука Windows")
        self.open_sound_settings_button.clicked.connect(self.open_sound_settings_requested.emit)
        btns.addWidget(self.open_sound_settings_button)
        lay.addLayout(btns)

        self.vbcable_status_label = qw.QLabel("")
        self.vbcable_status_label.setWordWrap(True)
        lay.addWidget(self.vbcable_status_label)
        lay.addStretch(1)

        nav = qw.QHBoxLayout()
        self.skip_button = qw.QPushButton("Пропустить")
        self.skip_button.setProperty("variant", "quiet")
        self.skip_button.clicked.connect(self.skip_requested.emit)
        nav.addWidget(self.skip_button)
        nav.addStretch(1)
        self.next_step1_button = qw.QPushButton("Далее →")
        self.next_step1_button.setProperty("variant", "primary")
        self.next_step1_button.clicked.connect(self.next_requested.emit)
        nav.addWidget(self.next_step1_button)
        lay.addLayout(nav)


class HeadphonesStepPage(qw.QWidget):
    """Step 2: Physical headphones selection and Left/Right channel check."""

    refresh_requested = Signal()
    device_index_changed = Signal(int)
    headphones_text_changed = Signal(str)
    test_lr_requested = Signal()
    back_requested = Signal()
    next_requested = Signal()

    def __init__(self, headphones_model: str, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        lay = qw.QVBoxLayout(self)
        lay.setSpacing(12)

        title = qw.QLabel("Шаг 2. Выбор ваших наушников и тест L / R")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        lay.addWidget(title)

        out_row = qw.QHBoxLayout()
        self.output_device_combo = qw.QComboBox()
        self.output_device_combo.currentIndexChanged.connect(self.device_index_changed.emit)
        out_row.addWidget(self.output_device_combo, 1)

        self.refresh_devices_button = qw.QPushButton("Обновить")
        self.refresh_devices_button.clicked.connect(self.refresh_requested.emit)
        out_row.addWidget(self.refresh_devices_button)
        lay.addLayout(out_row)

        hp_lbl = qw.QLabel("Название наушников:")
        hp_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        lay.addWidget(hp_lbl)

        self.headphones_combo = qw.QComboBox()
        self.headphones_combo.setEditable(True)
        self.headphones_combo.addItems(texts.HEADPHONE_PRESETS)
        self.headphones_combo.setCurrentText(headphones_model)
        self.headphones_combo.currentTextChanged.connect(self.headphones_text_changed.emit)
        lay.addWidget(self.headphones_combo)

        self.test_lr_button = qw.QPushButton("Проверить Левый и Правый (L / R)")
        self.test_lr_button.setProperty("variant", "accent_outline")
        self.test_lr_button.clicked.connect(self.test_lr_requested.emit)
        lay.addWidget(self.test_lr_button)

        self.lr_status_label = qw.QLabel("")
        self.lr_status_label.setStyleSheet(f"color: {CYAN}; font-size: 12px;")
        lay.addWidget(self.lr_status_label)
        lay.addStretch(1)

        nav = qw.QHBoxLayout()
        self.back_step2_button = qw.QPushButton("← Назад")
        self.back_step2_button.clicked.connect(self.back_requested.emit)
        nav.addWidget(self.back_step2_button)
        nav.addStretch(1)
        self.next_step2_button = qw.QPushButton("Далее →")
        self.next_step2_button.setProperty("variant", "primary")
        self.next_step2_button.clicked.connect(self.next_requested.emit)
        nav.addWidget(self.next_step2_button)
        lay.addLayout(nav)


class SignalCheckStepPage(qw.QWidget):
    """Step 3: Live signal check before landing on the main screen."""

    probe_requested = Signal()
    back_requested = Signal()
    finish_requested = Signal()

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        lay = qw.QVBoxLayout(self)
        lay.setSpacing(12)

        title = qw.QLabel("Шаг 3. Проверка живого сигнала")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        lay.addWidget(title)

        hint = qw.QLabel(
            "Включите любую музыку, видео или голос в браузере и нажмите «Проверить сигнал»."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px;")
        lay.addWidget(hint)

        self.check_signal_button = qw.QPushButton("Проверить сигнал")
        self.check_signal_button.setProperty("variant", "accent_outline")
        self.check_signal_button.clicked.connect(self.probe_requested.emit)
        lay.addWidget(self.check_signal_button)

        self.signal_meter_bar = qw.QProgressBar()
        self.signal_meter_bar.setRange(0, 100)
        self.signal_meter_bar.setValue(0)
        self.signal_meter_bar.setFormat("Уровень входа: %p%")
        lay.addWidget(self.signal_meter_bar)

        self.signal_status_label = qw.QLabel("")
        self.signal_status_label.setWordWrap(True)
        lay.addWidget(self.signal_status_label)
        lay.addStretch(1)

        nav = qw.QHBoxLayout()
        self.back_step3_button = qw.QPushButton("← Назад")
        self.back_step3_button.clicked.connect(self.back_requested.emit)
        nav.addWidget(self.back_step3_button)
        nav.addStretch(1)
        self.finish_button = qw.QPushButton("Готово")
        self.finish_button.setProperty("variant", "primary")
        self.finish_button.clicked.connect(self.finish_requested.emit)
        nav.addWidget(self.finish_button)
        lay.addLayout(nav)
