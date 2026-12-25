"""Minimalist completion screen with Before/After toggle and single Apply button."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.audio_helpers import list_preview_stimuli, render_enhancer_preview
from speechclarity.ui.signal_lamp_widget import SignalLampWidget, audio_duration_ms


class WizardDoneWidget(qw.QWidget):
    """Final 'Готово' screen: checkmark, Было/Стало toggle, and 'Применить и включить'."""

    apply_requested = Signal()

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
        self._settings = SoundEnhancerSettings(enabled=True)
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(20)
        root.addStretch(1)

        self.check_label = qw.QLabel("✓")
        self.check_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.check_label.setFixedSize(76, 76)
        self.check_label.setStyleSheet(
            "font-size: 40px; font-weight: bold; color: #ffffff; "
            "background-color: #16a34a; border-radius: 38px;"
        )
        root.addWidget(self.check_label, alignment=Qt.AlignmentFlag.AlignCenter)

        self.title_label = qw.QLabel("Готово")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-size: 26px; font-weight: bold;")
        root.addWidget(self.title_label)

        self.signal_lamp = SignalLampWidget("", diameter=44, active_color="#34d399")
        root.addWidget(self.signal_lamp, alignment=Qt.AlignmentFlag.AlignCenter)

        toggle_row = qw.QHBoxLayout()
        toggle_row.setSpacing(12)
        toggle_row.addStretch(1)
        self.before_button = qw.QPushButton("Было")
        self.after_button = qw.QPushButton("Стало")
        self._group = qw.QButtonGroup(self)
        self._group.setExclusive(True)
        for btn in (self.before_button, self.after_button):
            btn.setCheckable(True)
            btn.setMinimumSize(148, 52)
            btn.setStyleSheet(
                "QPushButton { font-size: 16px; font-weight: bold; border-radius: 8px; "
                "background-color: #27272a; color: #e4e4e7; }"
                "QPushButton:checked { background-color: #2563eb; color: #ffffff; }"
            )
            self._group.addButton(btn)
            toggle_row.addWidget(btn)
        toggle_row.addStretch(1)
        self.after_button.setChecked(True)
        self.before_button.clicked.connect(lambda: self.play_preview(corrected=False))
        self.after_button.clicked.connect(lambda: self.play_preview(corrected=True))
        root.addLayout(toggle_row)

        root.addSpacing(8)

        self.apply_button = qw.QPushButton("Применить и включить")
        self.apply_button.setMinimumSize(280, 58)
        self.apply_button.setStyleSheet(
            "font-size: 18px; font-weight: bold; background-color: #16a34a; "
            "color: #ffffff; border-radius: 10px; padding: 0 24px;"
        )
        self.apply_button.clicked.connect(self.apply_requested.emit)
        root.addWidget(self.apply_button, alignment=Qt.AlignmentFlag.AlignCenter)
        root.addStretch(1)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def set_settings(self, settings: SoundEnhancerSettings) -> None:
        self._settings = settings.model_copy(deep=True)
        self.after_button.setChecked(True)

    def play_preview(self, *, corrected: bool, blocking: bool = False) -> bool:
        stims = list_preview_stimuli(self.repository)
        if self.repository is None or not stims:
            return False
        self.audio_backend.stop()
        mono = self.repository.load_audio(stims[0].id)
        sr = self.repository.sample_rate_hz
        audio = render_enhancer_preview(
            mono,
            self._settings,
            corrected=corrected,
            match_mode="none",
            sample_rate_hz=sr,
        )
        (self.after_button if corrected else self.before_button).setChecked(True)
        self.audio_backend.play(audio, sample_rate_hz=sr, blocking=blocking)
        self.signal_lamp.pulse_for(audio_duration_ms(audio, sr))
        return True

    def stop_preview(self) -> None:
        self.audio_backend.stop()
        self.signal_lamp.stop()
