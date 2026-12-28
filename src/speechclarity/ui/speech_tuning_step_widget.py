"""Step 2 widget of the minimalist tuning wizard: clean-speech 4-AFC syllables."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.core.speech_tuning_session import (
    SpeechTuningConfig,
    SpeechTuningPrompt,
    SpeechTuningReport,
    SpeechTuningSession,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import EarChannel, EarSide, SoundEnhancerSettings
from speechclarity.ui.signal_lamp_widget import SignalLampWidget, audio_duration_ms
from speechclarity.ui.theme import CYAN, TEAL

_EAR_LABELS: dict[EarChannel, str] = {
    "left": "Левое ухо",
    "right": "Правое ухо",
    "binaural": "Оба уха",
}


class SpeechTuningStepWidget(qw.QWidget):
    """Minimalist Step 2: lamp + ear label + 4 syllable buttons + quiet 'Не разобрал'."""

    tuning_completed = Signal(object)
    tuning_skipped = Signal()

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
        self.session: SpeechTuningSession | None = None
        self.last_report: SpeechTuningReport | None = None
        self._draft_settings = SoundEnhancerSettings(enabled=False)
        self._baseline_eq_db: dict[EarSide, dict[int, float]] | None = None
        self._choice_values: list[str] = ["", "", "", ""]
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(18)
        root.addStretch(1)

        self.signal_lamp = SignalLampWidget("", diameter=64, active_color=CYAN)
        root.addWidget(self.signal_lamp, alignment=Qt.AlignmentFlag.AlignCenter)

        self.ear_label = qw.QLabel("Левое ухо")
        self.ear_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ear_label.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {CYAN};")
        root.addWidget(self.ear_label)

        grid = qw.QGridLayout()
        grid.setSpacing(12)
        self.choice_buttons: list[qw.QPushButton] = []
        for idx in range(4):
            btn = qw.QPushButton("")
            btn.setMinimumHeight(68)
            btn.setStyleSheet("font-size: 19px; font-weight: 700; border-radius: 12px;")
            btn.clicked.connect(lambda _checked=False, i=idx: self._on_choice_clicked(i))
            grid.addWidget(btn, idx // 2, idx % 2)
            self.choice_buttons.append(btn)
        root.addLayout(grid)

        self.unheard_button = qw.QPushButton("Не разобрал")
        self.unheard_button.setMinimumHeight(40)
        self.unheard_button.setProperty("variant", "quiet")
        self.unheard_button.setStyleSheet("font-size: 14px;")
        self.unheard_button.clicked.connect(lambda: self.submit_response(""))
        root.addWidget(self.unheard_button, alignment=Qt.AlignmentFlag.AlignCenter)
        root.addStretch(1)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def set_draft_settings(
        self,
        settings: SoundEnhancerSettings,
        *,
        baseline_eq_db: dict[EarSide, dict[int, float]] | None = None,
    ) -> None:
        """Keep draft L/R EQ with clarity/dynamic/volume forced to 0 for clean Step 2."""
        self._draft_settings = settings.model_copy(
            update={"enabled": False, "clarity": 0.0, "dynamic_boost": 0.0, "volume_db": 0.0},
            deep=True,
        )
        if baseline_eq_db is not None:
            self._baseline_eq_db = {
                "left": dict(baseline_eq_db["left"]),
                "right": dict(baseline_eq_db["right"]),
            }

    def is_running(self) -> bool:
        return self.session is not None

    def start_session(
        self,
        *,
        config: SpeechTuningConfig | None = None,
        seed: int = 42,
        auto_play: bool = True,
    ) -> bool:
        """Start clean-speech 4-AFC tuning (no pink noise, 0/0/0 enhancer params)."""
        self.abort_if_running()
        if self.repository is None or not self.repository.available_bands():
            self.tuning_skipped.emit()
            return False
        effective_cfg = config if config is not None else SpeechTuningConfig(pink_noise_snr_db=None)
        self.session = SpeechTuningSession(
            self.repository,
            draft_settings=self._draft_settings,
            baseline_eq_db=self._baseline_eq_db,
            ear_mode="separate",
            config=effective_cfg,
            audio_backend=self.audio_backend,
            seed=seed,
        )
        prompt = (
            self.session.play_current(blocking=False) if auto_play else self.session.next_trial()
        )
        self._render_prompt(prompt, played=auto_play)
        return True

    def submit_response(self, user_response: str) -> None:
        if self.session is None or self.session.current_prompt is None:
            return
        self.audio_backend.stop()
        self.signal_lamp.stop()
        self.session.submit_response(user_response)
        if self.session.is_finished:
            report = self.session.build_report()
            self.session = None
            self.last_report = report
            self.tuning_completed.emit(report)
            return
        next_prompt = self.session.play_current(blocking=False)
        self._render_prompt(next_prompt, played=True)

    def abort_if_running(self) -> None:
        self.audio_backend.stop()
        self.signal_lamp.stop()
        self.session = None

    def _on_choice_clicked(self, index: int) -> None:
        if 0 <= index < len(self._choice_values):
            self.submit_response(self._choice_values[index])

    def _render_prompt(self, prompt: SpeechTuningPrompt, *, played: bool) -> None:
        ear_color = TEAL if prompt.ear == "right" else CYAN
        self.ear_label.setText(_EAR_LABELS[prompt.ear])
        self.ear_label.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {ear_color};")
        self.signal_lamp.set_active_color(ear_color)
        for idx, btn in enumerate(self.choice_buttons):
            if idx < len(prompt.choices):
                text = prompt.choices[idx]
                self._choice_values[idx] = text
                btn.setText(text)
                btn.setVisible(True)
            else:
                self._choice_values[idx] = ""
                btn.setText("")
                btn.setVisible(False)
        if played:
            self.signal_lamp.pulse_for(audio_duration_ms(prompt.audio, prompt.sample_rate_hz))
        else:
            self.signal_lamp.stop()
