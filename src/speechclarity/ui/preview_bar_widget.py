"""Compact Before/After preview player card for DetailsView."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6 import QtWidgets as qw

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.audio_helpers import list_preview_stimuli, render_enhancer_preview
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class PreviewBarWidget(qw.QFrame):
    """Balanced male/female phrase selector with Before/After audition buttons."""

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        settings_provider: Callable[[], SoundEnhancerSettings],
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        self.repository = repository
        self.audio_backend = audio_backend
        self._settings_provider = settings_provider
        self._preview_active = False
        self.last_rendered_audio: np.ndarray | None = None

        layout = qw.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        head = qw.QHBoxLayout()
        title = qw.QLabel("ПРОСЛУШИВАНИЕ «ДО / ПОСЛЕ»")
        title.setStyleSheet(
            f"color: {CYAN}; font-size: 12px; font-weight: 700; letter-spacing: 1px;"
        )
        head.addWidget(title)
        head.addStretch(1)
        self.status_label = qw.QLabel("Остановлено")
        self.status_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        head.addWidget(self.status_label)
        layout.addLayout(head)

        self.preview_combo = qw.QComboBox()
        layout.addWidget(self.preview_combo)

        controls = qw.QHBoxLayout()
        controls.setSpacing(10)

        radios = qw.QHBoxLayout()
        self.before_radio = qw.QRadioButton("До")
        self.after_radio = qw.QRadioButton("После")
        self.after_radio.setChecked(True)
        self.before_radio.toggled.connect(self._on_mode_toggled)
        radios.addWidget(self.before_radio)
        radios.addWidget(self.after_radio)
        controls.addLayout(radios)
        controls.addStretch(1)

        self.play_button = qw.QPushButton("▶ Слушать")
        self.play_button.setProperty("variant", "primary")
        self.stop_button = qw.QPushButton("■ Стоп")
        self.play_button.clicked.connect(lambda: self.play(blocking=False))
        self.stop_button.clicked.connect(self.stop)
        controls.addWidget(self.play_button)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)

        self.set_repository(repository)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        self.preview_combo.clear()
        for stim in list_preview_stimuli(repository):
            tag = "Жен." if stim.voice_gender == "female" else "Муж."
            self.preview_combo.addItem(f"[{tag}] {stim.text}", stim.id)

    def play(self, *, blocking: bool = False) -> bool:
        if self.repository is None:
            self.status_label.setText("Аудиобаза недоступна.")
            return False
        stim_id = self.preview_combo.currentData()
        if not isinstance(stim_id, str) or not stim_id:
            self.status_label.setText("Нет доступных контрольных фраз.")
            return False
        self.audio_backend.stop()
        mono = self.repository.load_audio(stim_id)
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        corrected = self.after_radio.isChecked()
        # render_enhancer_preview always pans mono to stereo (N, 2) before apply_enhancer,
        # so independent L/R EQ filters (_sos_left / _sos_right) are always applied.
        rendered = render_enhancer_preview(
            mono,
            self._settings_provider(),
            corrected=corrected,
            match_mode="none",
            sample_rate_hz=sr,
        )
        self.last_rendered_audio = rendered
        self.audio_backend.play(rendered, sample_rate_hz=sr, blocking=blocking)
        self._preview_active = not blocking
        mode = "После" if corrected else "До"
        self.status_label.setText(f"Играет: {mode}")
        self.status_label.setStyleSheet(f"color: {CYAN}; font-size: 12px; font-weight: 600;")
        return True

    def stop(self) -> None:
        self._preview_active = False
        self.audio_backend.stop()
        self.status_label.setText("Остановлено")
        self.status_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")

    def refresh_if_active(self) -> None:
        if self._preview_active and self.after_radio.isChecked():
            self.play(blocking=False)

    def _on_mode_toggled(self) -> None:
        if self._preview_active:
            self.play(blocking=False)
