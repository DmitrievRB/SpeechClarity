"""Step 2 widget of the 5-step tuning wizard: express 4-AFC consonant/sibilant tuning."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.core.ax_session import ReplayLimitExceededError
from speechclarity.core.speech_tuning_session import (
    SpeechTuningConfig,
    SpeechTuningPrompt,
    SpeechTuningReport,
    SpeechTuningSession,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import EarSide, SoundEnhancerSettings


class SpeechTuningStepWidget(qw.QWidget):
    """Express per-ear 4-AFC sibilant/consonant tuning over draft Step 1 L/R EQ."""

    tuning_completed = Signal(object)
    tuning_skipped = Signal()

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        hint_text: str,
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

        self._build_ui(hint_text)
        self.set_repository(repository)

    def _build_ui(self, hint_text: str) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(10)

        self.inner_stack = qw.QStackedWidget()
        root.addWidget(self.inner_stack, 1)

        # Page 0: intro, start/skip controls, and SpeechTuningReport summary.
        summary_page = qw.QWidget()
        summary_layout = qw.QVBoxLayout(summary_page)
        summary_layout.setSpacing(10)

        heading = qw.QLabel("Шаг 2 — Речевая доводка шипящих и согласных (L/R)")
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")
        summary_layout.addWidget(heading)

        hint = qw.QLabel(hint_text)
        hint.setWordWrap(True)
        summary_layout.addWidget(hint)

        btn_row = qw.QHBoxLayout()
        self.start_button = qw.QPushButton("Начать речевую доводку (L/R)")
        self.start_button.setMinimumHeight(46)
        self.start_button.setStyleSheet(
            "font-size: 15px; font-weight: bold; background-color: #2563eb; color: #ffffff;"
        )
        self.start_button.clicked.connect(lambda: self.start_session())
        self.skip_button = qw.QPushButton("Пропустить (оставить черновой EQ)")
        self.skip_button.setMinimumHeight(46)
        self.skip_button.clicked.connect(self.skip_step)
        btn_row.addWidget(self.start_button, 2)
        btn_row.addWidget(self.skip_button, 1)
        summary_layout.addLayout(btn_row)

        self.status_label = qw.QLabel(
            "Этап рекомендован: уточняет полосы 2–6 кГц поверх чернового L/R эквалайзера."
        )
        self.status_label.setWordWrap(True)
        summary_layout.addWidget(self.status_label)

        self.report_table = qw.QTableWidget(0, 6)
        self.report_table.setHorizontalHeaderLabels(
            ["Ухо", "Частота (Гц)", "Было (дБ)", "Стало (дБ)", "Дельта", "Точность"]
        )
        self.report_table.setEditTriggers(qw.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.report_table.horizontalHeader().setSectionResizeMode(
            qw.QHeaderView.ResizeMode.Stretch
        )
        summary_layout.addWidget(self.report_table, 1)

        self.summary_text_label = qw.QLabel("")
        self.summary_text_label.setWordWrap(True)
        self.summary_text_label.setStyleSheet("color: #93c5fd; font-size: 12px;")
        summary_layout.addWidget(self.summary_text_label)

        # Page 1: active 4-AFC trial prompt.
        trial_page = qw.QWidget()
        trial_layout = qw.QVBoxLayout(trial_page)
        trial_layout.setSpacing(12)

        self.progress_bar = qw.QProgressBar()
        self.progress_bar.setRange(0, 100)
        trial_layout.addWidget(self.progress_bar)

        self.ear_band_label = qw.QLabel("")
        self.ear_band_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        trial_layout.addWidget(self.ear_band_label)

        self.voice_label = qw.QLabel("")
        self.voice_label.setStyleSheet("color: #a1a1aa; font-size: 13px;")
        trial_layout.addWidget(self.voice_label)

        prompt_lbl = qw.QLabel("Выберите услышанный слог или слово:")
        prompt_lbl.setStyleSheet("font-size: 14px;")
        trial_layout.addWidget(prompt_lbl)

        grid = qw.QGridLayout()
        grid.setSpacing(10)
        self.choice_buttons: list[qw.QPushButton] = []
        for idx in range(4):
            btn = qw.QPushButton("")
            btn.setMinimumHeight(54)
            btn.setStyleSheet("font-size: 16px; font-weight: bold;")
            btn.clicked.connect(lambda _checked=False, i=idx: self._on_choice_clicked(i))
            grid.addWidget(btn, idx // 2, idx % 2)
            self.choice_buttons.append(btn)
        trial_layout.addLayout(grid)

        ctrl_row = qw.QHBoxLayout()
        self.replay_button = qw.QPushButton("Повторить (осталось: 1)")
        self.replay_button.setMinimumHeight(40)
        self.replay_button.clicked.connect(lambda: self.replay_current(blocking=False))
        self.unheard_button = qw.QPushButton("Не слышу / Не разобрал")
        self.unheard_button.setMinimumHeight(40)
        self.unheard_button.clicked.connect(lambda: self.submit_response(""))
        self.abort_button = qw.QPushButton("Отменить")
        self.abort_button.setMinimumHeight(40)
        self.abort_button.clicked.connect(self.abort_if_running)
        ctrl_row.addWidget(self.replay_button)
        ctrl_row.addWidget(self.unheard_button, 1)
        ctrl_row.addWidget(self.abort_button)
        trial_layout.addLayout(ctrl_row)

        self.trial_status_label = qw.QLabel("")
        self.trial_status_label.setWordWrap(True)
        self.trial_status_label.setStyleSheet("color: #fcd34d; font-size: 12px;")
        trial_layout.addWidget(self.trial_status_label)
        trial_layout.addStretch(1)

        self.inner_stack.addWidget(summary_page)
        self.inner_stack.addWidget(trial_page)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        has_repo = repository is not None and bool(repository.available_bands())
        self.start_button.setEnabled(has_repo)
        if not has_repo:
            self.status_label.setText(
                "Аудиобаза недоступна — нажмите «Пропустить», чтобы сохранить черновой EQ."
            )

    def set_draft_settings(
        self,
        settings: SoundEnhancerSettings,
        *,
        baseline_eq_db: dict[EarSide, dict[int, float]] | None = None,
    ) -> None:
        """Set draft Step 1 L/R EQ and optional fixed baseline for ±4 dB bounds."""
        self._draft_settings = settings.model_copy(deep=True)
        if baseline_eq_db is not None:
            self._baseline_eq_db = {
                "left": dict(baseline_eq_db["left"]),
                "right": dict(baseline_eq_db["right"]),
            }

    def is_running(self) -> bool:
        return self.session is not None and self.inner_stack.currentIndex() == 1

    def start_session(
        self,
        *,
        config: SpeechTuningConfig | None = None,
        seed: int = 42,
        auto_play: bool = True,
    ) -> bool:
        """Start an express per-ear 4-AFC SpeechTuningSession."""
        if self.repository is None:
            self.status_label.setText("Аудиобаза недоступна — невозможно запустить тест.")
            return False
        self.audio_backend.stop()
        self.session = SpeechTuningSession(
            self.repository,
            draft_settings=self._draft_settings,
            baseline_eq_db=self._baseline_eq_db,
            ear_mode="separate",
            config=config,
            audio_backend=self.audio_backend,
            seed=seed,
        )
        self.inner_stack.setCurrentIndex(1)
        prompt = self.session.play_current(blocking=False) if auto_play else (
            self.session.next_trial()
        )
        self._render_prompt(prompt)
        return True

    def replay_current(self, *, blocking: bool = False) -> bool:
        if self.session is None or self.session.current_prompt is None:
            return False
        try:
            prompt = self.session.replay_current(blocking=blocking)
        except ReplayLimitExceededError:
            self.replay_button.setEnabled(False)
            self.trial_status_label.setText("Лимит повторов исчерпан (макс. 1 повтор на пробу).")
            return False
        self._render_prompt(prompt)
        return True

    def submit_response(self, user_response: str) -> None:
        if self.session is None or self.session.current_prompt is None:
            return
        self.audio_backend.stop()
        self.session.submit_response(user_response)
        if self.session.is_finished:
            report = self.session.build_report()
            self.session = None
            self.last_report = report
            self.show_report(report)
            self.inner_stack.setCurrentIndex(0)
            self.tuning_completed.emit(report)
            return
        next_prompt = self.session.play_current(blocking=False)
        self._render_prompt(next_prompt)

    def skip_step(self) -> None:
        self.abort_if_running()
        self.status_label.setText(
            "Речевая доводка пропущена — сохранён черновой L/R эквалайзер с Шага 1."
        )
        self.tuning_skipped.emit()

    def abort_if_running(self) -> None:
        if self.session is not None:
            self.audio_backend.stop()
            self.session = None
            self.status_label.setText(
                "Речевая доводка отменена — черновой L/R эквалайзер не изменён."
            )
        self.inner_stack.setCurrentIndex(0)

    def show_report(self, report: SpeechTuningReport) -> None:
        """Populate the per-ear adjustment table and text summary from report."""
        self.report_table.setRowCount(len(report.adjustments))
        for row, adj in enumerate(report.adjustments):
            ear_txt = "Левое (L)" if adj.ear == "left" else "Правое (R)"
            values = (
                ear_txt,
                str(adj.band_hz),
                f"{adj.initial_gain_db:+.1f}",
                f"{adj.new_gain_db:+.1f}",
                f"{adj.delta_db:+.1f}" if adj.changed else "0.0",
                f"{adj.accuracy:.0%} ({adj.correct_count}/{adj.trials_count})",
            )
            for col, text in enumerate(values):
                item = qw.QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.report_table.setItem(row, col, item)
        self.summary_text_label.setText(report.summary_text)
        self.start_button.setText("Повторить речевую доводку (L/R)")
        if report.changed_bands:
            self.status_label.setText(
                f"Готово: точность {report.overall_accuracy:.0%}, "
                f"уточнено полос: {len(report.changed_bands)}. Перейдите к шагу 3 «Чёткость»."
            )
        else:
            self.status_label.setText(
                f"Готово: точность {report.overall_accuracy:.0%}, "
                "корректировка полос не потребовалась. Перейдите к шагу 3 «Чёткость»."
            )

    def _on_choice_clicked(self, index: int) -> None:
        if 0 <= index < len(self._choice_values):
            self.submit_response(self._choice_values[index])

    def _render_prompt(self, prompt: SpeechTuningPrompt) -> None:
        assert self.session is not None
        ear_txt = "Левое ухо (L)" if prompt.ear == "left" else (
            "Правое ухо (R)" if prompt.ear == "right" else "Оба уха (L+R)"
        )
        self.ear_band_label.setText(
            f"{ear_txt} • Полоса {prompt.band_hz} Гц • "
            f"Проба {prompt.trial_index + 1} из {prompt.total_trials}"
        )
        voice_txt = "Женский голос" if prompt.voice_gender == "female" else "Мужской голос"
        self.voice_label.setText(voice_txt)
        self.progress_bar.setValue(int(round(self.session.progress_fraction() * 100.0)))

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

        remaining = max(0, prompt.max_replays - prompt.replays_used)
        self.replay_button.setText(f"Повторить (осталось: {remaining})")
        self.replay_button.setEnabled(prompt.can_replay)
        self.trial_status_label.setText(
            "" if prompt.can_replay else "Повтор использован (доступен не более 1 раза на пробу)."
        )
