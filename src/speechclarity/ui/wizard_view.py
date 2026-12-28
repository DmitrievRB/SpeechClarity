"""Minimalist fully automatic 5-step hearing test wizard (zero sliders/tables/dB)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.config import RESULTS_DIR
from speechclarity.core.speech_tuning_session import SpeechTuningConfig, SpeechTuningReport
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.models import (
    ACTIVE_ENHANCER_FILENAME,
    EarSide,
    HearingProfile,
    SoundEnhancerSettings,
)
from speechclarity.ui.auto_step_widgets import (
    ClarityAutoStepWidget,
    DynamicAutoStepWidget,
    VolumeAutoStepWidget,
)
from speechclarity.ui.eq_step_widget import EqStepWidget
from speechclarity.ui.speech_tuning_step_widget import SpeechTuningStepWidget
from speechclarity.ui.wizard_done_widget import WizardDoneWidget

_DONE_INDEX = 5


class TuningWizardView(qw.QWidget):
    """Automatic 5-step flow: Tone L/R -> Syllables -> Clarity A/B -> Dynamic -> Volume -> Done."""

    settings_applied = Signal(object)
    back_to_main_requested = Signal()

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        live_stream: LiveAudioStream | None = None,
        results_dir: Path = RESULTS_DIR,
        enhancer_path: Path | None = None,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self.live_stream = live_stream
        self.results_dir = Path(results_dir)
        self.enhancer_path = (
            Path(enhancer_path)
            if enhancer_path is not None
            else self.results_dir / ACTIVE_ENHANCER_FILENAME
        )
        self.settings = SoundEnhancerSettings(enabled=False)
        self._tone_baseline_eq_db: dict[EarSide, dict[int, float]] = {
            "left": dict(self.settings.eq_left_db),
            "right": dict(self.settings.eq_right_db),
        }
        self._headphones_model = "Walker WBT-83"
        self._tone_config: ToneSweepConfig | None = None
        self._speech_config: SpeechTuningConfig | None = None
        self._seed = 42
        self._auto_play = True
        self._bypass_active = False
        self.last_saved_path: Path | None = None

        self._build_ui()
        self._update_header(0)

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 22)
        root.setSpacing(12)

        header = qw.QHBoxLayout()
        self.step_label = qw.QLabel("Шаг 1 из 5")
        self.step_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #94a3b8;")
        header.addWidget(self.step_label)

        self.bypass_badge = qw.QLabel("Обработка на паузе")
        self.bypass_badge.setStyleSheet(
            "background-color: rgba(6, 182, 212, 0.14); color: #67e8f9; "
            "border: 1px solid rgba(34, 211, 238, 0.35); font-size: 12px; "
            "font-weight: 600; padding: 3px 10px; border-radius: 10px;"
        )
        self.bypass_badge.setVisible(False)
        header.addWidget(self.bypass_badge)

        header.addStretch(1)

        self.close_button = qw.QPushButton("Отмена")
        self.close_button.clicked.connect(self.cancel_and_close)
        header.addWidget(self.close_button)
        root.addLayout(header)

        self.step_progress = qw.QProgressBar()
        self.step_progress.setRange(0, 5)
        self.step_progress.setValue(1)
        self.step_progress.setTextVisible(False)
        self.step_progress.setFixedHeight(6)
        root.addWidget(self.step_progress)

        self.stack = qw.QStackedWidget()
        root.addWidget(self.stack, 1)

        self.eq_step = EqStepWidget(self.audio_backend)
        self.eq_step.profile_measured.connect(self._on_profile_measured)

        self.speech_tuning_step = SpeechTuningStepWidget(self.repository, self.audio_backend)
        self.speech_tuning_step.tuning_completed.connect(self._on_speech_tuning_completed)
        self.speech_tuning_step.tuning_skipped.connect(self._on_speech_tuning_skipped)

        self.clarity_step = ClarityAutoStepWidget(self.repository, self.audio_backend)
        self.clarity_step.completed.connect(self._on_clarity_completed)

        self.dynamic_step = DynamicAutoStepWidget(self.repository, self.audio_backend)
        self.dynamic_step.completed.connect(self._on_dynamic_completed)

        self.volume_step = VolumeAutoStepWidget(self.repository, self.audio_backend)
        self.volume_step.completed.connect(self._on_volume_completed)

        self.done_step = WizardDoneWidget(self.repository, self.audio_backend)
        self.done_step.apply_requested.connect(self.apply_settings)

        for widget in (
            self.eq_step,
            self.speech_tuning_step,
            self.clarity_step,
            self.dynamic_step,
            self.volume_step,
            self.done_step,
        ):
            self.stack.addWidget(widget)

    @property
    def is_bypass_active(self) -> bool:
        return self._bypass_active

    def current_step(self) -> int:
        return self.stack.currentIndex()

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        self.speech_tuning_step.set_repository(repository)
        self.clarity_step.set_repository(repository)
        self.dynamic_step.set_repository(repository)
        self.volume_step.set_repository(repository)
        self.done_step.set_repository(repository)

    def set_live_stream(self, live_stream: LiveAudioStream | None) -> None:
        self.live_stream = live_stream
        self.bypass_badge.setVisible(self._bypass_active and self.live_stream is not None)

    def start_fresh_test(
        self,
        *,
        headphones_model: str | None = None,
        auto_play: bool = True,
        tone_config: ToneSweepConfig | None = None,
        speech_config: SpeechTuningConfig | None = None,
        seed: int = 42,
    ) -> None:
        """Reset EQ/clarity/dynamic/volume strictly to 0, bypass live stream, start Step 1."""
        self._abort_sessions_and_timers()
        self._tone_config = tone_config
        self._speech_config = speech_config
        self._seed = seed
        self._auto_play = auto_play
        if headphones_model is not None:
            self._headphones_model = headphones_model.strip() or "Walker WBT-83"

        self.settings = SoundEnhancerSettings(
            enabled=False,
            headphones_model=self._headphones_model,
        )
        self._tone_baseline_eq_db = {
            "left": dict(self.settings.eq_left_db),
            "right": dict(self.settings.eq_right_db),
        }
        self.eq_step.set_headphones_model(self._headphones_model)
        self._set_bypass(True)
        self._update_header(0)
        self.stack.setCurrentIndex(0)
        self.eq_step.start_test(
            config=tone_config,
            auto_play=auto_play,
            headphones_model=self._headphones_model,
        )

    def build_final_settings(self) -> SoundEnhancerSettings:
        """Build validated enabled=True settings with all measured_* fields populated."""
        measured_eq = (
            {side: dict(gains) for side, gains in self.settings.measured_eq_db.items()}
            if self.settings.measured_eq_db is not None
            else {
                "left": dict(self.settings.eq_left_db),
                "right": dict(self.settings.eq_right_db),
            }
        )
        return SoundEnhancerSettings(
            enabled=True,
            eq_left_db=dict(self.settings.eq_left_db),
            eq_right_db=dict(self.settings.eq_right_db),
            clarity=self.settings.clarity,
            dynamic_boost=self.settings.dynamic_boost,
            volume_db=self.settings.volume_db,
            headphones_model=self._headphones_model,
            timestamp=datetime.now(UTC),
            measured_eq_db=measured_eq,
            measured_clarity=self.settings.clarity,
            measured_dynamic_boost=self.settings.dynamic_boost,
            measured_volume_db=self.settings.volume_db,
        )

    def apply_settings(self) -> SoundEnhancerSettings:
        """Save active_enhancer.json, update live stream, disable bypass, and emit signal."""
        self.done_step.stop_preview()
        final = self.build_final_settings()
        saved_path = final.save_json(self.enhancer_path)
        self.settings = final
        self.last_saved_path = saved_path
        if self.live_stream is not None:
            self.live_stream.update_settings(final)
        self._set_bypass(False)
        self.settings_applied.emit(final)
        return final

    def cancel_and_close(self) -> None:
        self.stop_all()
        self.back_to_main_requested.emit()

    def stop_all(self) -> None:
        self._abort_sessions_and_timers()
        self._set_bypass(False)

    def _abort_sessions_and_timers(self) -> None:
        self.eq_step.abort_if_running()
        self.speech_tuning_step.abort_if_running()
        self.clarity_step.abort_if_running()
        self.dynamic_step.abort_if_running()
        self.volume_step.abort_if_running()
        self.done_step.stop_preview()

    def _set_bypass(self, bypassed: bool) -> None:
        target = bool(bypassed)
        if target != self._bypass_active:
            self._bypass_active = target
            if self.live_stream is not None:
                self.live_stream.set_bypass(target)
        self.bypass_badge.setVisible(self._bypass_active and self.live_stream is not None)

    def _update_header(self, index: int) -> None:
        if index >= _DONE_INDEX:
            self.step_label.setText("Готово")
            self.step_progress.setValue(5)
            self.close_button.setText("Закрыть")
        else:
            self.step_label.setText(f"Шаг {index + 1} из 5")
            self.step_progress.setValue(index + 1)
            self.close_button.setText("Отмена")

    def _on_profile_measured(self, profile: HearingProfile) -> None:
        measured = SoundEnhancerSettings.from_hearing_profile(profile, enabled=False)
        self._headphones_model = measured.headphones_model
        self._tone_baseline_eq_db = {
            "left": dict(measured.eq_left_db),
            "right": dict(measured.eq_right_db),
        }
        self.settings = SoundEnhancerSettings(
            enabled=False,
            eq_left_db=dict(measured.eq_left_db),
            eq_right_db=dict(measured.eq_right_db),
            clarity=0.0,
            dynamic_boost=0.0,
            volume_db=0.0,
            headphones_model=measured.headphones_model,
            timestamp=measured.timestamp,
            measured_eq_db={
                "left": dict(measured.eq_left_db),
                "right": dict(measured.eq_right_db),
            },
        )
        self.speech_tuning_step.set_draft_settings(
            self.settings, baseline_eq_db=self._tone_baseline_eq_db
        )
        self._update_header(1)
        self.stack.setCurrentIndex(1)
        self.speech_tuning_step.start_session(
            config=self._speech_config,
            seed=self._seed,
            auto_play=self._auto_play,
        )

    def _on_speech_tuning_completed(self, report: SpeechTuningReport) -> None:
        tuned_left = dict(report.tuned_settings.eq_left_db)
        tuned_right = dict(report.tuned_settings.eq_right_db)
        self.settings = self.settings.model_copy(
            update={
                "eq_left_db": tuned_left,
                "eq_right_db": tuned_right,
                "clarity": 0.0,
                "dynamic_boost": 0.0,
                "volume_db": 0.0,
                "measured_eq_db": {"left": dict(tuned_left), "right": dict(tuned_right)},
            }
        )
        self._start_clarity_step()

    def _on_speech_tuning_skipped(self) -> None:
        self._start_clarity_step()

    def _start_clarity_step(self) -> None:
        eq_only = self.settings.model_copy(
            update={"enabled": False, "clarity": 0.0, "dynamic_boost": 0.0, "volume_db": 0.0}
        )
        self._update_header(2)
        self.stack.setCurrentIndex(2)
        self.clarity_step.start_session(eq_only, seed=self._seed, auto_play=self._auto_play)

    def _on_clarity_completed(self, clarity: float) -> None:
        self.settings = self.settings.model_copy(
            update={"clarity": float(clarity), "measured_clarity": float(clarity)}
        )
        base = self.settings.model_copy(update={"dynamic_boost": 0.0, "volume_db": 0.0})
        self._update_header(3)
        self.stack.setCurrentIndex(3)
        self.dynamic_step.start_session(base, seed=self._seed, auto_play=self._auto_play)

    def _on_dynamic_completed(self, dynamic_boost: float) -> None:
        self.settings = self.settings.model_copy(
            update={
                "dynamic_boost": float(dynamic_boost),
                "measured_dynamic_boost": float(dynamic_boost),
            }
        )
        base = self.settings.model_copy(update={"volume_db": 0.0})
        self._update_header(4)
        self.stack.setCurrentIndex(4)
        self.volume_step.start_session(base, seed=self._seed, auto_play=self._auto_play)

    def _on_volume_completed(self, volume_db: float) -> None:
        self.settings = self.settings.model_copy(
            update={"volume_db": float(volume_db), "measured_volume_db": float(volume_db)}
        )
        self.done_step.set_settings(self.settings)
        self._update_header(_DONE_INDEX)
        self.stack.setCurrentIndex(_DONE_INDEX)
