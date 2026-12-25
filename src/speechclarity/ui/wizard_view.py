"""5-step Sound Enhancer tuning wizard: Tone L/R -> Speech -> Clarity -> Dynamic -> Volume."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets as qw
from PySide6.QtCore import Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.config import RESULTS_DIR
from speechclarity.core.speech_tuning_session import SpeechTuningReport
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import (
    ACTIVE_ENHANCER_FILENAME,
    EarSide,
    HearingProfile,
    SoundEnhancerSettings,
)
from speechclarity.ui import texts
from speechclarity.ui.audio_helpers import build_dynamic_preview_audio, list_clarity_stimuli
from speechclarity.ui.enhancer_step_widget import EnhancerStepWidget
from speechclarity.ui.eq_step_widget import EqStepWidget
from speechclarity.ui.speech_tuning_step_widget import SpeechTuningStepWidget

_STEP_TITLES: tuple[str, ...] = (
    "1. Тональный порог (L/R)",
    "2. Речевая доводка (L/R)",
    "3. Чёткость",
    "4. Динамическое усиление",
    "5. Громкость и До/После",
)


def _dynamic_preview_preprocess(mono: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    return build_dynamic_preview_audio(mono, sample_rate_hz=sample_rate_hz)


class TuningWizardView(qw.QWidget):
    """5-step interactive wizard producing and applying SoundEnhancerSettings."""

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
        self.last_saved_path: Path | None = None

        self._build_ui()
        self.go_to_step(0)

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(10)

        self._step_labels: list[qw.QLabel] = []
        steps_row = qw.QHBoxLayout()
        for title in _STEP_TITLES:
            lbl = qw.QLabel(title)
            steps_row.addWidget(lbl)
            self._step_labels.append(lbl)
        steps_row.addStretch(1)
        root.addLayout(steps_row)

        self.stack = qw.QStackedWidget()
        root.addWidget(self.stack, 1)

        self.eq_step = EqStepWidget(self.audio_backend, hint_text=texts.WIZARD_EQ_HINT)
        self.eq_step.profile_measured.connect(self.set_profile)

        self.speech_tuning_step = SpeechTuningStepWidget(
            self.repository,
            self.audio_backend,
            hint_text=texts.WIZARD_SPEECH_TUNING_HINT,
        )
        self.speech_tuning_step.set_draft_settings(
            self.settings, baseline_eq_db=self._tone_baseline_eq_db
        )
        self.speech_tuning_step.tuning_completed.connect(self._on_speech_tuning_completed)
        self.speech_tuning_step.tuning_skipped.connect(self._on_speech_tuning_skipped)

        self.clarity_step = EnhancerStepWidget(
            self.repository,
            self.audio_backend,
            settings_provider=self._clarity_after_settings,
            baseline_settings_provider=self._clarity_baseline_settings,
            before_label="До (эквалайзер без чёткости)",
            after_label="После (+ Чёткость)",
            title="Шаг 3 — Чёткость (0–10)",
            hint_text=texts.WIZARD_CLARITY_HINT,
            param_label="Чёткость (акцент на разборчивости 2.5–6.5 кГц)",
            min_value=0.0,
            max_value=10.0,
            step_size=0.5,
            unit_fmt="{value:.1f} / 10",
            match_mode="midband",
            stimuli_provider=list_clarity_stimuli,
        )
        self.clarity_step.value_changed.connect(self._on_clarity_changed)

        self.dynamic_step = EnhancerStepWidget(
            self.repository,
            self.audio_backend,
            settings_provider=self._dynamic_after_settings,
            baseline_settings_provider=self._dynamic_baseline_settings,
            before_label="До (EQ + Чёткость)",
            after_label="После (+ Динамическое усиление)",
            title="Шаг 4 — Динамическое усиление (0–10)",
            hint_text=texts.WIZARD_DYNAMIC_HINT,
            param_label="Динамическое усиление (подъём тихих согласных)",
            min_value=0.0,
            max_value=10.0,
            step_size=0.5,
            unit_fmt="{value:.1f} / 10",
            match_mode="peak_loud",
            audio_preprocessor=_dynamic_preview_preprocess,
        )
        self.dynamic_step.value_changed.connect(self._on_dynamic_changed)

        self.volume_step = EnhancerStepWidget(
            self.repository,
            self.audio_backend,
            settings_provider=self._preview_settings,
            baseline_settings_provider=None,
            before_label="До (исходный звук без обработки)",
            after_label="После (весь профиль целиком)",
            title="Шаг 5 — Минимально комфортная громкость (−18…+12 дБ) и финальное сравнение",
            hint_text=texts.WIZARD_VOLUME_HINT,
            param_label="Выходная громкость (дБ)",
            min_value=-18.0,
            max_value=12.0,
            initial_value=0.0,
            step_size=0.5,
            unit_fmt="{value:+.1f} дБ",
            match_rms=False,
            match_mode="none",
            show_gender_shortcuts=True,
        )
        self.volume_step.value_changed.connect(self._on_volume_changed)

        for widget in (
            self.eq_step,
            self.speech_tuning_step,
            self.clarity_step,
            self.dynamic_step,
            self.volume_step,
        ):
            self.stack.addWidget(widget)

        self.apply_status_label = qw.QLabel(texts.WIZARD_APPLY_HINT)
        self.apply_status_label.setWordWrap(True)
        self.apply_status_label.setStyleSheet("color: #a1a1aa; font-size: 13px;")
        root.addWidget(self.apply_status_label)

        footer = qw.QHBoxLayout()
        self.home_button = qw.QPushButton("На главную")
        self.prev_button = qw.QPushButton("← Назад")
        self.next_button = qw.QPushButton("Далее →")
        self.apply_button = qw.QPushButton("Применить настройки")
        self.apply_button.setMinimumHeight(44)
        self.apply_button.setStyleSheet(
            "font-size: 15px; font-weight: bold; background-color: #15803d; color: #ffffff;"
        )

        self.home_button.clicked.connect(self._on_home_clicked)
        self.prev_button.clicked.connect(lambda: self.go_to_step(self.current_step() - 1))
        self.next_button.clicked.connect(lambda: self.go_to_step(self.current_step() + 1))
        self.apply_button.clicked.connect(self.apply_settings)

        footer.addWidget(self.home_button)
        footer.addStretch(1)
        footer.addWidget(self.prev_button)
        footer.addWidget(self.next_button)
        footer.addWidget(self.apply_button)
        root.addLayout(footer)

    def current_step(self) -> int:
        return self.stack.currentIndex()

    def go_to_step(self, index: int) -> None:
        clamped = max(0, min(self.stack.count() - 1, index))
        self._stop_previews()
        if clamped != 0:
            self.eq_step.abort_if_running()
        if clamped != 1:
            self.speech_tuning_step.abort_if_running()
        else:
            self.speech_tuning_step.set_draft_settings(
                self.settings, baseline_eq_db=self._tone_baseline_eq_db
            )
        self.stack.setCurrentIndex(clamped)
        for idx, lbl in enumerate(self._step_labels):
            if idx == clamped:
                lbl.setStyleSheet("font-weight: bold; color: #60a5fa;")
            else:
                lbl.setStyleSheet("color: #9ca3af;")
        self.prev_button.setEnabled(clamped > 0)
        self.next_button.setVisible(clamped < self.stack.count() - 1)
        self.apply_button.setVisible(clamped == self.stack.count() - 1)
        self.apply_status_label.setVisible(clamped == self.stack.count() - 1)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        self.speech_tuning_step.set_repository(repository)
        for step in (self.clarity_step, self.dynamic_step, self.volume_step):
            step.set_repository(repository)

    def set_live_stream(self, live_stream: LiveAudioStream | None) -> None:
        self.live_stream = live_stream

    def set_profile(self, profile: HearingProfile) -> None:
        """Populate Step 1 EQ gains and measured_eq_db from a HearingProfile."""
        measured = SoundEnhancerSettings.from_hearing_profile(profile, enabled=False)
        self._tone_baseline_eq_db = {
            "left": dict(measured.eq_left_db),
            "right": dict(measured.eq_right_db),
        }
        self.settings = self.settings.model_copy(
            update={
                "eq_left_db": dict(measured.eq_left_db),
                "eq_right_db": dict(measured.eq_right_db),
                "measured_eq_db": {
                    "left": dict(measured.eq_left_db),
                    "right": dict(measured.eq_right_db),
                },
                "headphones_model": measured.headphones_model,
                "timestamp": measured.timestamp,
            }
        )
        self.eq_step.set_headphones_model(measured.headphones_model)
        self.eq_step.set_measured_eq(measured.eq_left_db, measured.eq_right_db, measured=True)
        self.speech_tuning_step.set_draft_settings(
            self.settings, baseline_eq_db=self._tone_baseline_eq_db
        )

    def load_settings(self, settings: SoundEnhancerSettings) -> None:
        """Pre-fill wizard controls from existing SoundEnhancerSettings."""
        self.settings = settings.model_copy(deep=True)
        if settings.measured_eq_db is not None:
            self._tone_baseline_eq_db = {
                "left": dict(settings.measured_eq_db.get("left", settings.eq_left_db)),
                "right": dict(settings.measured_eq_db.get("right", settings.eq_right_db)),
            }
        else:
            self._tone_baseline_eq_db = {
                "left": dict(settings.eq_left_db),
                "right": dict(settings.eq_right_db),
            }
        self.eq_step.set_headphones_model(settings.headphones_model)
        self.eq_step.set_measured_eq(
            settings.eq_left_db,
            settings.eq_right_db,
            measured=settings.measured_eq_db is not None,
        )
        self.speech_tuning_step.set_draft_settings(
            self.settings, baseline_eq_db=self._tone_baseline_eq_db
        )
        self.clarity_step.set_value(settings.clarity)
        self.dynamic_step.set_value(settings.dynamic_boost)
        self.volume_step.set_value(settings.volume_db)

    def build_final_settings(self) -> SoundEnhancerSettings:
        """Build validated enabled=True settings with all measured_* fields populated."""
        measured_eq = (
            {
                side: dict(gains)
                for side, gains in self.settings.measured_eq_db.items()
            }
            if self.settings.measured_eq_db is not None
            else {
                "left": dict(self.settings.eq_left_db),
                "right": dict(self.settings.eq_right_db),
            }
        )
        clarity = self.clarity_step.value()
        dynamic_boost = self.dynamic_step.value()
        volume_db = self.volume_step.value()
        return SoundEnhancerSettings(
            enabled=True,
            eq_left_db=dict(self.settings.eq_left_db),
            eq_right_db=dict(self.settings.eq_right_db),
            clarity=clarity,
            dynamic_boost=dynamic_boost,
            volume_db=volume_db,
            headphones_model=self.eq_step.headphones_model(),
            timestamp=datetime.now(UTC),
            measured_eq_db=measured_eq,
            measured_clarity=clarity,
            measured_dynamic_boost=dynamic_boost,
            measured_volume_db=volume_db,
        )

    def apply_settings(self) -> SoundEnhancerSettings:
        """Save active_enhancer.json, hot-update live stream, and emit settings_applied."""
        self._stop_previews()
        final = self.build_final_settings()
        saved_path = final.save_json(self.enhancer_path)
        self.settings = final
        self.last_saved_path = saved_path
        if self.live_stream is not None:
            self.live_stream.update_settings(final)
            stream_note = " Живой поток обновлён."
        else:
            stream_note = ""
        self.apply_status_label.setText(
            f"Настройки применены и сохранены: {saved_path}.{stream_note}"
        )
        self.apply_status_label.setStyleSheet("color: #86efac; font-size: 13px;")
        self.settings_applied.emit(final)
        return final

    def stop_all(self) -> None:
        self.eq_step.abort_if_running()
        self.speech_tuning_step.abort_if_running()
        self._stop_previews()

    def _stop_previews(self) -> None:
        for step in (self.clarity_step, self.dynamic_step, self.volume_step):
            step.stop_preview()

    def _clarity_baseline_settings(self) -> SoundEnhancerSettings:
        return self.settings.model_copy(
            update={
                "enabled": True,
                "clarity": 0.0,
                "dynamic_boost": 0.0,
                "volume_db": 0.0,
            }
        )

    def _clarity_after_settings(self) -> SoundEnhancerSettings:
        return self.settings.model_copy(
            update={
                "enabled": True,
                "clarity": self.clarity_step.value(),
                "dynamic_boost": 0.0,
                "volume_db": 0.0,
            }
        )

    def _dynamic_baseline_settings(self) -> SoundEnhancerSettings:
        return self._clarity_after_settings()

    def _dynamic_after_settings(self) -> SoundEnhancerSettings:
        return self.settings.model_copy(
            update={
                "enabled": True,
                "clarity": self.clarity_step.value(),
                "dynamic_boost": self.dynamic_step.value(),
                "volume_db": 0.0,
            }
        )

    def _preview_settings(self) -> SoundEnhancerSettings:
        return self.settings.model_copy(
            update={
                "enabled": True,
                "clarity": self.clarity_step.value(),
                "dynamic_boost": self.dynamic_step.value(),
                "volume_db": self.volume_step.value(),
            }
        )

    def _on_speech_tuning_completed(self, report: SpeechTuningReport) -> None:
        tuned_left = dict(report.tuned_settings.eq_left_db)
        tuned_right = dict(report.tuned_settings.eq_right_db)
        self.settings = self.settings.model_copy(
            update={
                "eq_left_db": tuned_left,
                "eq_right_db": tuned_right,
                "measured_eq_db": {"left": dict(tuned_left), "right": dict(tuned_right)},
            }
        )
        self.eq_step.set_measured_eq(tuned_left, tuned_right, measured=True)
        self.speech_tuning_step.set_draft_settings(
            self.settings, baseline_eq_db=self._tone_baseline_eq_db
        )

    def _on_speech_tuning_skipped(self) -> None:
        self.go_to_step(2)

    def _on_clarity_changed(self, value: float) -> None:
        self.settings = self.settings.model_copy(
            update={"clarity": value, "measured_clarity": value}
        )

    def _on_dynamic_changed(self, value: float) -> None:
        self.settings = self.settings.model_copy(
            update={"dynamic_boost": value, "measured_dynamic_boost": value}
        )

    def _on_volume_changed(self, value: float) -> None:
        self.settings = self.settings.model_copy(
            update={"volume_db": value, "measured_volume_db": value}
        )

    def _on_home_clicked(self) -> None:
        self.stop_all()
        self.back_to_main_requested.emit()
