"""Minimalist completion screen with Before/After toggle and single Apply button."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.audio_helpers import list_preview_stimuli, render_enhancer_preview
from speechclarity.ui.signal_lamp_widget import SignalLampWidget, audio_duration_ms
from speechclarity.ui.theme import CYAN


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
            f"font-size: 38px; font-weight: 700; color: {CYAN}; "
            "background-color: rgba(6, 182, 212, 0.16); "
            f"border: 2px solid {CYAN}; border-radius: 38px;"
        )
        root.addWidget(self.check_label, alignment=Qt.AlignmentFlag.AlignCenter)

        self.title_label = qw.QLabel("Готово")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-size: 26px; font-weight: 700;")
        root.addWidget(self.title_label)

        self.signal_lamp = SignalLampWidget("", diameter=44, active_color=CYAN)
        root.addWidget(self.signal_lamp, alignment=Qt.AlignmentFlag.AlignCenter)

        toggle_row = qw.QHBoxLayout()
        toggle_row.addStretch(1)
        seg = qw.QFrame()
        seg.setProperty("segmented", True)
        seg_layout = qw.QHBoxLayout(seg)
        seg_layout.setContentsMargins(4, 4, 4, 4)
        seg_layout.setSpacing(4)
        self.before_button = qw.QPushButton("Было")
        self.after_button = qw.QPushButton("Стало")
        self._group = qw.QButtonGroup(self)
        self._group.setExclusive(True)
        for btn in (self.before_button, self.after_button):
            btn.setCheckable(True)
            btn.setProperty("segment", "toggle")
            btn.setMinimumSize(140, 44)
            btn.setStyleSheet("font-size: 16px;")
            self._group.addButton(btn)
            seg_layout.addWidget(btn)
        toggle_row.addWidget(seg)
        toggle_row.addStretch(1)
        self.after_button.setChecked(True)
        self.before_button.clicked.connect(lambda: self.play_preview(corrected=False))
        self.after_button.clicked.connect(lambda: self.play_preview(corrected=True))
        root.addLayout(toggle_row)

        root.addSpacing(8)

        self.apply_button = qw.QPushButton("Применить и включить")
        self.apply_button.setProperty("variant", "primary")
        self.apply_button.setMinimumSize(280, 56)
        self.apply_button.setStyleSheet("font-size: 17px; border-radius: 12px; padding: 0 24px;")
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
