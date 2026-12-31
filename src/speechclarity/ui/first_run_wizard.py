"""3-step first-run connection wizard (VB-Cable -> Headphones + L/R -> Live signal)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6 import QtWidgets as qw
from PySide6.QtCore import QTimer, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.devices import (
    StreamDeviceInfo,
    clean_device_label,
    find_vbcable_input_device,
    list_physical_output_devices,
    query_all_devices,
)
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.audio.windows_audio import WindowsAudioRouter
from speechclarity.config import DEFAULT_HEADPHONES_MODEL, SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.audio_helpers import build_channel_check_audio
from speechclarity.ui.first_run_steps import (
    HeadphonesStepPage,
    SignalCheckStepPage,
    VbCableStepPage,
)
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class FirstRunWizardDialog(qw.QDialog):
    """Guided 3-step audio connection wizard, shown on first launch and reusable anytime."""

    completed = Signal()
    output_device_selected = Signal(object, object)
    headphones_selected = Signal(str)
    refresh_devices_requested = Signal()

    def __init__(
        self,
        *,
        audio_backend: AudioBackend,
        live_stream: LiveAudioStream | None,
        audio_router: WindowsAudioRouter,
        repository: StimulusRepository | None,
        settings_provider: Callable[[], SoundEnhancerSettings],
        on_ensure_stream: Callable[[], None] | None = None,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.audio_backend = audio_backend
        self.live_stream = live_stream
        self.audio_router = audio_router
        self.repository = repository
        self._settings_provider = settings_provider
        self._on_ensure_stream = on_ensure_stream
        self._ring_cursor = 0
        self._signal_detected = False

        self.setWindowTitle("SpeechClarity — Мастер подключения")
        self.setMinimumWidth(560)
        self._probe_timer = QTimer(self)
        self._probe_timer.setInterval(100)
        self._probe_timer.timeout.connect(self._poll_live_signal)

        self._build_ui()
        self.refresh_devices()
        self.check_vbcable()
        self._go_to_step(0)

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        self.step_label = qw.QLabel("Шаг 1 из 3")
        self.step_label.setStyleSheet(f"color: {CYAN}; font-size: 13px; font-weight: 700;")
        root.addWidget(self.step_label)

        self.progress = qw.QProgressBar()
        self.progress.setRange(0, 3)
        self.progress.setValue(1)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        root.addWidget(self.progress)

        self.step1_page = VbCableStepPage(self)
        self.step2_page = HeadphonesStepPage(self._settings_provider().headphones_model, self)
        self.step3_page = SignalCheckStepPage(self)

        # Expose key controls directly for wiring and tests.
        self.check_vbcable_button = self.step1_page.check_vbcable_button
        self.open_sound_settings_button = self.step1_page.open_sound_settings_button
        self.vbcable_status_label = self.step1_page.vbcable_status_label
        self.skip_button = self.step1_page.skip_button
        self.next_step1_button = self.step1_page.next_step1_button

        self.output_device_combo = self.step2_page.output_device_combo
        self.refresh_devices_button = self.step2_page.refresh_devices_button
        self.headphones_combo = self.step2_page.headphones_combo
        self.test_lr_button = self.step2_page.test_lr_button
        self.lr_status_label = self.step2_page.lr_status_label
        self.back_step2_button = self.step2_page.back_step2_button
        self.next_step2_button = self.step2_page.next_step2_button

        self.check_signal_button = self.step3_page.check_signal_button
        self.signal_meter_bar = self.step3_page.signal_meter_bar
        self.signal_status_label = self.step3_page.signal_status_label
        self.back_step3_button = self.step3_page.back_step3_button
        self.finish_button = self.step3_page.finish_button

        self.stack = qw.QStackedWidget()
        for page in (self.step1_page, self.step2_page, self.step3_page):
            self.stack.addWidget(page)
        root.addWidget(self.stack, 1)

        self.step1_page.check_requested.connect(self.check_vbcable)
        self.step1_page.open_sound_settings_requested.connect(self.audio_router.open_sound_settings)
        self.step1_page.skip_requested.connect(lambda: self._go_to_step(1))
        self.step1_page.next_requested.connect(lambda: self._go_to_step(1))

        self.step2_page.refresh_requested.connect(self.refresh_devices)
        self.step2_page.device_index_changed.connect(self._on_device_changed)
        self.step2_page.headphones_text_changed.connect(self.headphones_selected.emit)
        self.step2_page.test_lr_requested.connect(self.play_lr_check)
        self.step2_page.back_requested.connect(lambda: self._go_to_step(0))
        self.step2_page.next_requested.connect(lambda: self._go_to_step(2))

        self.step3_page.probe_requested.connect(self.start_signal_probe)
        self.step3_page.back_requested.connect(lambda: self._go_to_step(1))
        self.step3_page.finish_requested.connect(self.finish_wizard)

    def current_step(self) -> int:
        return self.stack.currentIndex()

    def _go_to_step(self, index: int) -> None:
        idx = max(0, min(2, index))
        self.stack.setCurrentIndex(idx)
        self.step_label.setText(f"Шаг {idx + 1} из 3")
        self.progress.setValue(idx + 1)
        if idx == 2:
            self.start_signal_probe()
        else:
            self._stop_signal_probe()

    def check_vbcable(self) -> bool:
        devices = (
            self.live_stream.list_input_devices()
            if self.live_stream is not None
            else query_all_devices()
        )
        cable_dev = find_vbcable_input_device(devices)
        is_default = self.audio_router.is_vbcable_default_output()
        if cable_dev is None:
            self.vbcable_status_label.setStyleSheet("color: #fcd34d; font-size: 13px;")
            self.vbcable_status_label.setText(
                "VB-Cable не обнаружен. Установите драйвер или нажмите «Пропустить»."
            )
            return False
        self.vbcable_status_label.setStyleSheet(f"color: {CYAN}; font-size: 13px;")
        if is_default:
            self.vbcable_status_label.setText(
                f"Отлично! Найден {cable_dev.name}, звук Windows уже идёт в VB-Cable."
            )
        else:
            self.vbcable_status_label.setText(
                f"Кабель найден ({cable_dev.name}). Откройте параметры звука Windows и "
                "выберите «CABLE Input» устройством вывода по умолчанию."
            )
        return True

    def refresh_devices(self) -> None:
        self.refresh_devices_requested.emit()
        raw: list[StreamDeviceInfo] = (
            self.live_stream.list_output_devices()
            if self.live_stream is not None
            else query_all_devices()
        )
        physical = list_physical_output_devices(raw)
        s = self._settings_provider()
        self.output_device_combo.blockSignals(True)
        self.output_device_combo.clear()
        self.output_device_combo.addItem("Автовыбор (безопасный выход)", (None, None))
        matched = 0
        for dev in physical:
            api = dev.hostapi_name.replace("Windows ", "") if dev.hostapi_name else ""
            lbl = f"{clean_device_label(dev.name)} ({api})" if api else dev.name
            self.output_device_combo.addItem(lbl, (dev.name, dev.hostapi_name or None))
            if s.output_device_name and dev.name.lower() == s.output_device_name.lower():
                matched = self.output_device_combo.count() - 1
        self.output_device_combo.setCurrentIndex(matched)
        self.output_device_combo.blockSignals(False)

    def _on_device_changed(self, idx: int) -> None:
        data = self.output_device_combo.itemData(idx)
        name, hostapi = data if isinstance(data, tuple) and len(data) == 2 else (None, None)
        self.output_device_selected.emit(name, hostapi)
        if name:
            clean = clean_device_label(name) or DEFAULT_HEADPHONES_MODEL
            self.headphones_combo.setCurrentText(clean)

    def play_lr_check(self) -> bool:
        sr = self.repository.sample_rate_hz if self.repository is not None else SAMPLE_RATE_HZ
        left = build_channel_check_audio("left", self.repository, sample_rate_hz=sr)
        right = build_channel_check_audio("right", self.repository, sample_rate_hz=sr)
        gap = np.zeros((max(1, int(round(0.25 * sr))), 2), dtype=np.float32)
        self.audio_backend.stop()
        self.audio_backend.play(np.vstack((left, gap, right)), sample_rate_hz=sr, blocking=False)
        self.lr_status_label.setText("Сейчас звучит: Левое ухо → Правое ухо")
        return True

    def start_signal_probe(self) -> None:
        self._signal_detected = False
        if self._on_ensure_stream is not None:
            self._on_ensure_stream()
        stream = self.live_stream
        if stream is None or not stream.is_running:
            self.signal_meter_bar.setValue(0)
            self.signal_status_label.setStyleSheet("color: #fcd34d; font-size: 13px;")
            self.signal_status_label.setText(
                "Поток пока не запущен (проверьте VB-Cable). "
                "Можно нажать «Готово» и настроить позже."
            )
            return
        stream.set_metering_enabled(True)
        ring = stream.feature_ring
        self._ring_cursor = ring.write_index if ring is not None else 0
        self.signal_status_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px;")
        self.signal_status_label.setText("Ожидаем звук... Включите музыку или видео на компьютере.")
        if not self._probe_timer.isActive():
            self._probe_timer.start()

    def _poll_live_signal(self) -> None:
        stream = self.live_stream
        ring = stream.feature_ring if stream is not None else None
        if stream is None or not stream.is_running or ring is None:
            return
        frames, self._ring_cursor, _overrun = ring.read_since(self._ring_cursor)
        if len(frames) == 0:
            return
        peak_energy = float(np.max(frames.pre_energy))
        dbfs = 10.0 * math.log10(max(peak_energy, 1e-10))
        pct = int(max(0, min(100, round((dbfs + 60.0) * (100.0 / 55.0)))))
        self.signal_meter_bar.setValue(pct)
        if peak_energy > 1e-6:
            self._signal_detected = True
            self.signal_status_label.setStyleSheet(f"color: {CYAN}; font-size: 13px;")
            self.signal_status_label.setText("Отлично! Живой звуковой сигнал поступает.")

    def _stop_signal_probe(self) -> None:
        if self._probe_timer.isActive():
            self._probe_timer.stop()
        if self.live_stream is not None:
            self.live_stream.set_metering_enabled(False)

    def finish_wizard(self) -> None:
        self._stop_signal_probe()
        self.completed.emit()
        self.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_signal_probe()
        super().closeEvent(event)
