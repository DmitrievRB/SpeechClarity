"""Minimalist automatic tuning step widgets for Steps 3, 4, and 5 (no sliders/dB)."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, QTimer, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.core.auto_tuning import (
    ClarityABPrompt,
    ClarityABSession,
    ClarityChoice,
    ClarityDynamicABPrompt,
    ClarityDynamicABSession,
    DynamicBoostSession,
    DynamicChoice,
    VolumeChoice,
    VolumeComfortSession,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.ui.signal_lamp_widget import SignalLampWidget, audio_duration_ms
from speechclarity.ui.theme import CYAN, TEAL

_BTN_PRIMARY = "font-size: 18px; font-weight: 700; border-radius: 12px;"
_BTN_QUIET = "font-size: 14px;"


class ClarityAutoStepWidget(qw.QWidget):
    """Step 3: blind A/B comparison with two lamps played sequentially."""

    completed = Signal(float)

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        pair_gap_ms: int = 300,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self.pair_gap_ms = max(0, int(pair_gap_ms))
        self.session: ClarityABSession | None = None
        self._play_token = 0
        self._waiting_for_b = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(20)
        root.addStretch(1)

        lamps_row = qw.QHBoxLayout()
        lamps_row.setSpacing(48)
        lamps_row.addStretch(1)
        self.lamp_a = SignalLampWidget("Вариант A", diameter=60, active_color=CYAN)
        self.lamp_b = SignalLampWidget("Вариант B", diameter=60, active_color=TEAL)
        lamps_row.addWidget(self.lamp_a)
        lamps_row.addWidget(self.lamp_b)
        lamps_row.addStretch(1)
        root.addLayout(lamps_row)

        btn_row = qw.QHBoxLayout()
        btn_row.setSpacing(14)
        self.choice_a_button = qw.QPushButton("A чётче")
        self.choice_same_button = qw.QPushButton("Одинаково")
        self.choice_b_button = qw.QPushButton("B чётче")
        for btn in (self.choice_a_button, self.choice_same_button, self.choice_b_button):
            btn.setMinimumHeight(74)
            btn.setStyleSheet(_BTN_PRIMARY)
            btn_row.addWidget(btn, 1)
        self.choice_a_button.clicked.connect(lambda: self.submit_choice("A"))
        self.choice_same_button.clicked.connect(lambda: self.submit_choice("same"))
        self.choice_b_button.clicked.connect(lambda: self.submit_choice("B"))
        root.addLayout(btn_row)

        self.replay_button = qw.QPushButton("Повторить")
        self.replay_button.setMinimumHeight(40)
        self.replay_button.setProperty("variant", "quiet")
        self.replay_button.setStyleSheet(_BTN_QUIET)
        self.replay_button.clicked.connect(self.play_pair)
        root.addWidget(self.replay_button, alignment=Qt.AlignmentFlag.AlignCenter)
        root.addStretch(1)

    @property
    def is_waiting_for_b(self) -> bool:
        return self._waiting_for_b

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def start_session(
        self,
        base_settings: SoundEnhancerSettings,
        *,
        seed: int = 42,
        auto_play: bool = True,
    ) -> bool:
        self.abort_if_running()
        if self.repository is None:
            self.completed.emit(0.0)
            return False
        self.session = ClarityABSession(
            self.repository,
            base_settings,
            audio_backend=self.audio_backend,
            seed=seed,
        )
        self.session.next_prompt()
        if auto_play:
            self.play_pair()
        return True

    def play_pair(self) -> None:
        if self.session is None or self.session.is_finished:
            return
        self._cancel_playback()
        prompt = self.session.next_prompt()
        token = self._play_token
        self.session.play_variant("A", blocking=False)
        dur_a = audio_duration_ms(prompt.audio_a, prompt.sample_rate_hz)
        self.lamp_a.pulse_for(dur_a)
        self.lamp_b.stop()
        self._waiting_for_b = True
        QTimer.singleShot(dur_a + self.pair_gap_ms, lambda: self._play_variant_b(token, prompt))

    def _play_variant_b(self, token: int, prompt: ClarityABPrompt) -> None:
        if token != self._play_token or self.session is None or self.session.is_finished:
            return
        self._waiting_for_b = False
        self.lamp_a.stop()
        self.audio_backend.stop()
        self.session.play_variant("B", blocking=False)
        dur_b = audio_duration_ms(prompt.audio_b, prompt.sample_rate_hz)
        self.lamp_b.pulse_for(dur_b)

    def submit_choice(self, choice: ClarityChoice) -> None:
        if self.session is None or self.session.is_finished:
            return
        self._cancel_playback()
        result = self.session.submit_response(choice)
        if result is not None:
            self.session = None
            self.completed.emit(result.clarity)
            return
        self.session.next_prompt()
        self.play_pair()

    def abort_if_running(self) -> None:
        self._cancel_playback()
        self.session = None

    def _cancel_playback(self) -> None:
        self._play_token += 1
        self._waiting_for_b = False
        self.audio_backend.stop()
        self.lamp_a.stop()
        self.lamp_b.stop()


class DynamicAutoStepWidget(qw.QWidget):
    """Step 4: automatic quiet-speech WDRC tuning on a single lamp."""

    completed = Signal(float)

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
        self.session: DynamicBoostSession | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(20)
        root.addStretch(1)

        self.signal_lamp = SignalLampWidget("", diameter=64, active_color=CYAN)
        root.addWidget(self.signal_lamp, alignment=Qt.AlignmentFlag.AlignCenter)

        btn_row = qw.QHBoxLayout()
        btn_row.setSpacing(14)
        self.too_quiet_button = qw.QPushButton("Тихо / Плохо")
        self.comfortable_button = qw.QPushButton("Хорошо слышно")
        self.too_harsh_button = qw.QPushButton("Резко / Шумно")
        self.comfortable_button.setProperty("variant", "primary")
        self.comfortable_button.setStyleSheet(_BTN_PRIMARY)
        self.too_quiet_button.setStyleSheet(_BTN_PRIMARY)
        self.too_harsh_button.setStyleSheet(_BTN_PRIMARY)
        for btn in (self.too_quiet_button, self.comfortable_button, self.too_harsh_button):
            btn.setMinimumHeight(74)
            btn_row.addWidget(btn, 1)
        self.too_quiet_button.clicked.connect(lambda: self.submit_choice("too_quiet"))
        self.comfortable_button.clicked.connect(lambda: self.submit_choice("comfortable"))
        self.too_harsh_button.clicked.connect(lambda: self.submit_choice("too_harsh"))
        root.addLayout(btn_row)

        self.replay_button = qw.QPushButton("Повторить")
        self.replay_button.setMinimumHeight(40)
        self.replay_button.setProperty("variant", "quiet")
        self.replay_button.setStyleSheet(_BTN_QUIET)
        self.replay_button.clicked.connect(self.play_current)
        root.addWidget(self.replay_button, alignment=Qt.AlignmentFlag.AlignCenter)
        root.addStretch(1)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def start_session(
        self,
        base_settings: SoundEnhancerSettings,
        *,
        seed: int = 42,
        auto_play: bool = True,
    ) -> bool:
        self.abort_if_running()
        if self.repository is None:
            self.completed.emit(0.0)
            return False
        self.session = DynamicBoostSession(
            self.repository,
            base_settings,
            audio_backend=self.audio_backend,
            seed=seed,
        )
        self.session.next_prompt()
        if auto_play:
            self.play_current()
        return True

    def play_current(self) -> None:
        if self.session is None or self.session.is_finished:
            return
        self.audio_backend.stop()
        prompt = self.session.play_current(blocking=False)
        self.signal_lamp.pulse_for(audio_duration_ms(prompt.audio, prompt.sample_rate_hz))

    def submit_choice(self, choice: DynamicChoice) -> None:
        if self.session is None or self.session.is_finished:
            return
        self.audio_backend.stop()
        self.signal_lamp.stop()
        result = self.session.submit_response(choice)
        if result is not None:
            self.session = None
            self.completed.emit(result.dynamic_boost)
            return
        self.play_current()

    def abort_if_running(self) -> None:
        self.audio_backend.stop()
        self.signal_lamp.stop()
        self.session = None


class VolumeAutoStepWidget(qw.QWidget):
    """Step 5: comfortable volume staircase with zero dB numbers displayed."""

    completed = Signal(float)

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
        self.session: VolumeComfortSession | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(20)
        root.addStretch(1)

        self.signal_lamp = SignalLampWidget("", diameter=64, active_color=CYAN)
        root.addWidget(self.signal_lamp, alignment=Qt.AlignmentFlag.AlignCenter)

        btn_row = qw.QHBoxLayout()
        btn_row.setSpacing(14)
        self.quieter_button = qw.QPushButton("Тише")
        self.comfortable_button = qw.QPushButton("Комфортно")
        self.louder_button = qw.QPushButton("Громче")
        self.comfortable_button.setProperty("variant", "primary")
        self.comfortable_button.setStyleSheet(_BTN_PRIMARY)
        self.quieter_button.setStyleSheet(_BTN_PRIMARY)
        self.louder_button.setStyleSheet(_BTN_PRIMARY)
        for btn in (self.quieter_button, self.comfortable_button, self.louder_button):
            btn.setMinimumHeight(74)
            btn_row.addWidget(btn, 1)
        self.quieter_button.clicked.connect(lambda: self.submit_choice("quieter"))
        self.comfortable_button.clicked.connect(lambda: self.submit_choice("comfortable"))
        self.louder_button.clicked.connect(lambda: self.submit_choice("louder"))
        root.addLayout(btn_row)

        self.replay_button = qw.QPushButton("Повторить")
        self.replay_button.setMinimumHeight(40)
        self.replay_button.setProperty("variant", "quiet")
        self.replay_button.setStyleSheet(_BTN_QUIET)
        self.replay_button.clicked.connect(self.play_current)
        root.addWidget(self.replay_button, alignment=Qt.AlignmentFlag.AlignCenter)
        root.addStretch(1)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def start_session(
        self,
        base_settings: SoundEnhancerSettings,
        *,
        seed: int = 42,
        auto_play: bool = True,
    ) -> bool:
        self.abort_if_running()
        if self.repository is None:
            self.completed.emit(0.0)
            return False
        self.session = VolumeComfortSession(
            self.repository,
            base_settings,
            audio_backend=self.audio_backend,
            seed=seed,
        )
        self.session.next_prompt()
        if auto_play:
            self.play_current()
        return True

    def play_current(self) -> None:
        if self.session is None or self.session.is_finished:
            return
        self.audio_backend.stop()
        prompt = self.session.play_current(blocking=False)
        self.signal_lamp.pulse_for(audio_duration_ms(prompt.audio, prompt.sample_rate_hz))

    def submit_choice(self, choice: VolumeChoice) -> None:
        if self.session is None or self.session.is_finished:
            return
        self.audio_backend.stop()
        self.signal_lamp.stop()
        result = self.session.submit_response(choice)
        if result is not None:
            self.session = None
            self.completed.emit(result.volume_db)
            return
        self.play_current()

    def abort_if_running(self) -> None:
        self.audio_backend.stop()
        self.signal_lamp.stop()
        self.session = None


class ClarityDynamicABStepWidget(qw.QWidget):
    """Step 3: short blind A/B comparison tuning clarity and dynamic boost together."""

    completed = Signal(float, float)

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        pair_gap_ms: int = 300,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self.pair_gap_ms = max(0, int(pair_gap_ms))
        self.session: ClarityDynamicABSession | None = None
        self._play_token = 0
        self._waiting_for_b = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(20)
        root.addStretch(1)

        lamps_row = qw.QHBoxLayout()
        lamps_row.setSpacing(48)
        lamps_row.addStretch(1)
        self.lamp_a = SignalLampWidget("Вариант A", diameter=60, active_color=CYAN)
        self.lamp_b = SignalLampWidget("Вариант B", diameter=60, active_color=TEAL)
        lamps_row.addWidget(self.lamp_a)
        lamps_row.addWidget(self.lamp_b)
        lamps_row.addStretch(1)
        root.addLayout(lamps_row)

        btn_row = qw.QHBoxLayout()
        btn_row.setSpacing(14)
        self.choice_a_button = qw.QPushButton("A лучше")
        self.choice_same_button = qw.QPushButton("Одинаково")
        self.choice_b_button = qw.QPushButton("B лучше")
        for btn in (self.choice_a_button, self.choice_same_button, self.choice_b_button):
            btn.setMinimumHeight(74)
            btn.setStyleSheet(_BTN_PRIMARY)
            btn_row.addWidget(btn, 1)
        self.choice_a_button.clicked.connect(lambda: self.submit_choice("A"))
        self.choice_same_button.clicked.connect(lambda: self.submit_choice("same"))
        self.choice_b_button.clicked.connect(lambda: self.submit_choice("B"))
        root.addLayout(btn_row)

        self.replay_button = qw.QPushButton("Повторить")
        self.replay_button.setMinimumHeight(40)
        self.replay_button.setProperty("variant", "quiet")
        self.replay_button.setStyleSheet(_BTN_QUIET)
        self.replay_button.clicked.connect(self.play_pair)
        root.addWidget(self.replay_button, alignment=Qt.AlignmentFlag.AlignCenter)
        root.addStretch(1)

    @property
    def is_waiting_for_b(self) -> bool:
        return self._waiting_for_b

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def start_session(
        self,
        base_settings: SoundEnhancerSettings,
        *,
        seed: int = 42,
        auto_play: bool = True,
    ) -> bool:
        self.abort_if_running()
        if self.repository is None:
            self.completed.emit(0.0, 0.0)
            return False
        self.session = ClarityDynamicABSession(
            self.repository,
            base_settings,
            audio_backend=self.audio_backend,
            seed=seed,
        )
        self.session.next_prompt()
        if auto_play:
            self.play_pair()
        return True

    def play_pair(self) -> None:
        if self.session is None or self.session.is_finished:
            return
        self._cancel_playback()
        prompt = self.session.next_prompt()
        token = self._play_token
        self.session.play_variant("A", blocking=False)
        dur_a = audio_duration_ms(prompt.audio_a, prompt.sample_rate_hz)
        self.lamp_a.pulse_for(dur_a)
        self.lamp_b.stop()
        self._waiting_for_b = True
        QTimer.singleShot(dur_a + self.pair_gap_ms, lambda: self._play_variant_b(token, prompt))

    def _play_variant_b(self, token: int, prompt: ClarityDynamicABPrompt) -> None:
        if token != self._play_token or self.session is None or self.session.is_finished:
            return
        self._waiting_for_b = False
        self.lamp_a.stop()
        self.audio_backend.stop()
        self.session.play_variant("B", blocking=False)
        dur_b = audio_duration_ms(prompt.audio_b, prompt.sample_rate_hz)
        self.lamp_b.pulse_for(dur_b)

    def submit_choice(self, choice: ClarityChoice) -> None:
        if self.session is None or self.session.is_finished:
            return
        self._cancel_playback()
        result = self.session.submit_response(choice)
        if result is not None:
            self.session = None
            self.completed.emit(result.clarity, result.dynamic_boost)
            return
        self.session.next_prompt()
        self.play_pair()

    def abort_if_running(self) -> None:
        self._cancel_playback()
        self.session = None

    def _cancel_playback(self) -> None:
        self._play_token += 1
        self._waiting_for_b = False
        self.audio_backend.stop()
        self.lamp_a.stop()
        self.lamp_b.stop()
