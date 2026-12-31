"""Step 1 widget of the minimalist tuning wizard (embeds TestView in minimal mode)."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import DEFAULT_BANDS_HZ, DEFAULT_HEADPHONES_MODEL
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.models import HearingProfile, SessionSettings
from speechclarity.ui.test_view import TestView


class EqStepWidget(qw.QWidget):
    """Step 1: lamp + ear label + 2 large buttons (Слышу / Не слышу), zero dB/tables."""

    profile_measured = Signal(object)

    def __init__(
        self,
        audio_backend: AudioBackend,
        *,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.audio_backend = audio_backend
        self._headphones_model = DEFAULT_HEADPHONES_MODEL
        layout = qw.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.test_view = TestView(self.audio_backend, minimal=True)
        self.test_view.test_completed.connect(self.profile_measured.emit)
        layout.addWidget(self.test_view, 1)

    def headphones_model(self) -> str:
        return self._headphones_model

    def set_headphones_model(self, model: str) -> None:
        self._headphones_model = model.strip() or DEFAULT_HEADPHONES_MODEL

    def start_test(
        self,
        *,
        config: ToneSweepConfig | None = None,
        auto_play: bool = True,
        headphones_model: str | None = None,
    ) -> None:
        """Start the embedded minimalist sequential L/R tone sweep."""
        if headphones_model is not None:
            self.set_headphones_model(headphones_model)
        settings = SessionSettings(
            headphones_model=self._headphones_model,
            ear_mode="separate",
            bands_hz=list(DEFAULT_BANDS_HZ),
            telephone_filter_300_3400hz=False,
            separate_voice_staircases=False,
        )
        self.test_view.start_tone_session(settings, config=config, auto_play=auto_play)

    def abort_if_running(self) -> None:
        """Abort active tone test if currently running."""
        if self.test_view.tone_session is not None:
            self.test_view.abort_session()
        else:
            self.test_view.signal_lamp.stop()

    def is_testing(self) -> bool:
        return self.test_view.tone_session is not None

    def set_measured_profile_hint(self, _profile: HearingProfile) -> None:
        """No-op hook retained for clean symmetry; minimalist Step 1 shows no tables."""
