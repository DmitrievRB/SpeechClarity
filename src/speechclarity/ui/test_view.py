"""Simple sequential tone-sweep hearing test view with visual signal indicator."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut

from speechclarity.audio.backend import AudioBackend
from speechclarity.core.tone_session import TonePrompt, ToneSweepConfig, ToneSweepSession
from speechclarity.domain.models import EarChannel, SessionSettings
from speechclarity.ui.signal_lamp_widget import SignalLampWidget, audio_duration_ms
from speechclarity.ui.texts import TONE_TEST_HINT
from speechclarity.ui.theme import CYAN, TEAL

_EAR_LABELS: dict[EarChannel, str] = {
    "left": "Левое ухо",
    "right": "Правое ухо",
    "binaural": "Оба уха",
}
_SIGNAL_INDICATOR_MS = 750
_AUTO_STEP_INTERVAL_MS = 1500


class TestView(qw.QWidget):
    """Minimalist sequential screen: one ear and one frequency at a time."""

    __test__ = False

    test_completed = Signal(object)
    test_aborted = Signal()

    def __init__(
        self,
        audio_backend: AudioBackend,
        *,
        minimal: bool = False,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.audio_backend = audio_backend
        self.minimal = minimal
        self.settings: SessionSettings | None = None
        self.tone_session: ToneSweepSession | None = None
        self._signal_token = 0

        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(_AUTO_STEP_INTERVAL_MS)
        self._auto_timer.timeout.connect(self._on_auto_step_tick)

        self._build_ui()
        self._setup_shortcuts()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(14)

        self.signal_lamp = SignalLampWidget("", diameter=64, active_color=CYAN)
        self.signal_lamp.setVisible(self.minimal)
        if self.minimal:
            root.addStretch(1)
            root.addWidget(self.signal_lamp, alignment=Qt.AlignmentFlag.AlignCenter)

        self.progress_label = qw.QLabel("Подготовка к проверке…")
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress_label.setStyleSheet("font-size: 20px; font-weight: bold;")
        root.addWidget(self.progress_label)

        self.progress_bar = qw.QProgressBar()
        self.progress_bar.setRange(0, 100)
        root.addWidget(self.progress_bar)

        self.hint_label = qw.QLabel(TONE_TEST_HINT)
        self.hint_label.setWordWrap(True)
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.hint_label)

        self.signal_indicator = qw.QLabel("Ожидание запуска")
        self.signal_indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.signal_indicator.setMinimumHeight(48)
        self.signal_indicator.setStyleSheet(
            "background-color: #1f2937; color: #cbd5e1; font-size: 16px; "
            "font-weight: bold; border-radius: 8px; padding: 8px;"
        )
        root.addWidget(self.signal_indicator)

        self.gentle_hint_label = qw.QLabel("")
        self.gentle_hint_label.setWordWrap(True)
        self.gentle_hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gentle_hint_label.setStyleSheet(
            "background-color: rgba(245, 158, 11, 0.14); color: #fde68a; "
            "border: 1px solid rgba(245, 158, 11, 0.35); border-radius: 10px; "
            "font-size: 13px; padding: 8px 12px;"
        )
        self.gentle_hint_label.setVisible(False)
        root.addWidget(self.gentle_hint_label)

        level_box = qw.QVBoxLayout()
        self.level_label = qw.QLabel("Уровень сигнала: —")
        self.level_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.level_label.setStyleSheet("font-size: 15px; color: #93c5fd;")
        level_box.addWidget(self.level_label)

        self.level_bar = qw.QProgressBar()
        self.level_bar.setRange(-60, -2)
        self.level_bar.setValue(-48)
        self.level_bar.setFormat("%v дБ")
        self.level_bar.setMinimumHeight(24)
        level_box.addWidget(self.level_bar)
        root.addLayout(level_box)

        if not self.minimal:
            root.addStretch(1)

        answer_row = qw.QHBoxLayout()
        answer_row.setSpacing(14)
        self.not_heard_button = qw.QPushButton(
            "Не слышу" if self.minimal else "Не слышу (сделать громче)"
        )
        self.not_heard_button.setMinimumHeight(76)
        self.not_heard_button.setStyleSheet(
            "font-size: 17px; font-weight: 700; border-radius: 12px;"
        )
        self.not_heard_button.clicked.connect(lambda: self.submit_response(False))

        self.heard_button = qw.QPushButton("Слышу" if self.minimal else "Слышу!")
        self.heard_button.setMinimumHeight(76)
        self.heard_button.setProperty("variant", "primary")
        self.heard_button.setStyleSheet(
            "font-size: 18px; font-weight: 700; border-radius: 12px;"
        )
        self.heard_button.clicked.connect(lambda: self.submit_response(True))

        answer_row.addWidget(self.not_heard_button, 1)
        answer_row.addWidget(self.heard_button, 1)
        root.addLayout(answer_row)

        self.replay_button = qw.QPushButton("Повторить этот же звук")
        self.replay_button.setMinimumHeight(44)
        self.replay_button.clicked.connect(self.replay_current)
        root.addWidget(self.replay_button)

        self.auto_step_checkbox = qw.QCheckBox(
            "Автоматически повышать громкость каждые 1.5 сек (нажимать только «Слышу!»)"
        )
        self.auto_step_checkbox.toggled.connect(self._on_auto_mode_toggled)
        root.addWidget(self.auto_step_checkbox)

        root.addStretch(1)

        footer = qw.QHBoxLayout()
        self.abort_button = qw.QPushButton("Прервать проверку")
        self.abort_button.clicked.connect(self.abort_session)
        footer.addWidget(self.abort_button)
        footer.addStretch(1)
        root.addLayout(footer)

        if self.minimal:
            for w in (
                self.progress_bar,
                self.hint_label,
                self.signal_indicator,
                self.level_label,
                self.level_bar,
                self.replay_button,
                self.auto_step_checkbox,
                self.abort_button,
            ):
                w.setVisible(False)

    def _setup_shortcuts(self) -> None:
        self._shortcut_heard = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self._shortcut_heard.activated.connect(lambda: self.submit_response(True))
        self._shortcut_up = QShortcut(QKeySequence(Qt.Key.Key_Up), self)
        self._shortcut_up.activated.connect(lambda: self.submit_response(False))

    def start_tone_session(
        self,
        settings: SessionSettings,
        *,
        config: ToneSweepConfig | None = None,
        auto_play: bool = True,
    ) -> None:
        """Start a fresh sequential pure-tone threshold sweep."""
        self._auto_timer.stop()
        self.audio_backend.stop()
        self.gentle_hint_label.setVisible(False)
        self.settings = settings
        self.tone_session = ToneSweepSession(
            ear_mode=settings.ear_mode,
            config=config,
            audio_backend=self.audio_backend,
        )
        prompt = self.tone_session.play_current(blocking=False) if auto_play else (
            self.tone_session.next_prompt()
        )
        self._update_ui(prompt, played=auto_play)
        self._sync_auto_timer()

    def replay_current(self) -> TonePrompt | None:
        """Replay the current ear/frequency tone without changing its level."""
        if self.tone_session is None or self.tone_session.is_finished:
            return None
        self.audio_backend.stop()
        prompt = self.tone_session.play_current(blocking=False)
        self._flash_signal_indicator(audio_duration_ms(prompt.audio, prompt.sample_rate_hz))
        return prompt

    def submit_response(self, heard: bool) -> None:
        """Handle 'Слышу!' (True) or 'Не слышу' (False)."""
        if self.tone_session is None or self.tone_session.is_finished:
            return
        self.audio_backend.stop()
        next_prompt = self.tone_session.submit_response(heard)
        if self.tone_session.last_was_false_alarm:
            self.gentle_hint_label.setText(
                "Сейчас была пауза для проверки — ничего страшного! "
                "Нажимайте «Слышу», только когда действительно услышите сигнал."
            )
            self.gentle_hint_label.setVisible(True)
        else:
            self.gentle_hint_label.setVisible(False)
        if next_prompt is None or self.tone_session.is_finished:
            self._finish_session()
            return
        self.tone_session.play_current(blocking=False)
        self._update_ui(next_prompt, played=True)
        self._sync_auto_timer()

    def abort_session(self) -> None:
        self._auto_timer.stop()
        self._signal_token += 1
        self.audio_backend.stop()
        self.signal_lamp.stop()
        self.gentle_hint_label.setVisible(False)
        self.tone_session = None
        self.test_aborted.emit()

    def _update_ui(self, prompt: TonePrompt, *, played: bool) -> None:
        assert self.tone_session is not None
        if self.minimal:
            self.progress_label.setText(_EAR_LABELS[prompt.ear])
            ear_color = TEAL if prompt.ear == "right" else CYAN
            self.signal_lamp.set_active_color(ear_color)
            self.progress_label.setStyleSheet(
                f"font-size: 22px; font-weight: 700; color: {ear_color};"
            )
            if played:
                self.signal_lamp.pulse_for(audio_duration_ms(prompt.audio, prompt.sample_rate_hz))
            else:
                self.signal_lamp.stop()
            return
        freq_desc = (
            f"Контрольная перепроверка {prompt.band_hz} Гц"
            if prompt.is_retest
            else (
                f"Частота {prompt.band_index_in_ear} из "
                f"{prompt.bands_per_ear}: {prompt.band_hz} Гц"
            )
        )
        self.progress_label.setText(f"{_EAR_LABELS[prompt.ear]} • {freq_desc}")
        self.progress_bar.setValue(int(round(self.tone_session.progress_fraction() * 100)))

        cfg = self.tone_session.config
        self.level_bar.setRange(int(round(cfg.min_dbfs)), int(round(cfg.max_dbfs)))
        self.level_bar.setValue(int(round(prompt.level_dbfs)))
        phase_txt = "поиск слышимости" if prompt.phase == "ascending" else "уточнение границы"
        note = f" ({prompt.last_change_note})" if prompt.last_change_note else ""
        self.level_label.setText(
            f"Уровень сигнала: {prompt.level_dbfs:.0f} дБ{note} • {phase_txt}"
        )

        if played:
            self._flash_signal_indicator(audio_duration_ms(prompt.audio, prompt.sample_rate_hz))
        else:
            self.signal_indicator.setText("Нажмите «Повторить этот же звук», чтобы прослушать")

    def _flash_signal_indicator(self, duration_ms: int = _SIGNAL_INDICATOR_MS) -> None:
        self._signal_token += 1
        token = self._signal_token
        if self.minimal:
            self.signal_lamp.pulse_for(duration_ms)
            return
        self.signal_indicator.setText("🔊 Сейчас идёт звук…")
        self.signal_indicator.setStyleSheet(
            "background-color: #1d4ed8; color: #ffffff; font-size: 16px; "
            "font-weight: bold; border-radius: 8px; padding: 8px;"
        )
        QTimer.singleShot(
            _SIGNAL_INDICATOR_MS,
            lambda: self._end_signal_flash(token),
        )

    def _end_signal_flash(self, token: int) -> None:
        if token != self._signal_token or self.tone_session is None:
            return
        self.signal_indicator.setText("Сигнал прозвучал — выберите ответ")
        self.signal_indicator.setStyleSheet(
            "background-color: #1f2937; color: #e2e8f0; font-size: 16px; "
            "font-weight: bold; border-radius: 8px; padding: 8px;"
        )

    def _on_auto_mode_toggled(self, _checked: bool) -> None:
        self._sync_auto_timer()

    def _sync_auto_timer(self) -> None:
        should_run = (
            self.auto_step_checkbox.isChecked()
            and self.tone_session is not None
            and not self.tone_session.is_finished
            and self.tone_session.current_prompt is not None
            and self.tone_session.current_prompt.phase == "ascending"
        )
        if should_run:
            self._auto_timer.start()
        else:
            self._auto_timer.stop()

    def _on_auto_step_tick(self) -> None:
        if (
            self.tone_session is None
            or self.tone_session.is_finished
            or self.tone_session.current_prompt is None
            or self.tone_session.current_prompt.phase != "ascending"
        ):
            self._auto_timer.stop()
            return
        self.submit_response(False)

    def _finish_session(self) -> None:
        self._auto_timer.stop()
        self._signal_token += 1
        self.signal_lamp.stop()
        self.gentle_hint_label.setVisible(False)
        if self.tone_session is None or self.settings is None:
            return
        profile = self.tone_session.build_profile(
            headphones_model=self.settings.headphones_model
        )
        self.tone_session = None
        self.test_completed.emit(profile)
