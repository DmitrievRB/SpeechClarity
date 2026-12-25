"""Step 1 widget of the 5-step enhancer tuning wizard (reuses TestView)."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import DEFAULT_BANDS_HZ
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.models import HearingProfile, SessionSettings
from speechclarity.ui.test_view import TestView


class EqStepWidget(qw.QWidget):
    """Step 1: L/R 6-band tone-sweep hearing check producing EQ gains."""

    profile_measured = Signal(object)

    def __init__(
        self,
        audio_backend: AudioBackend,
        *,
        hint_text: str,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.audio_backend = audio_backend
        self._build_ui(hint_text)

    def _build_ui(self, hint_text: str) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(10)

        self.inner_stack = qw.QStackedWidget()
        root.addWidget(self.inner_stack, 1)

        # Page 0: intro, headphones input, start button, and measured L/R EQ table.
        summary_page = qw.QWidget()
        summary_layout = qw.QVBoxLayout(summary_page)
        summary_layout.setSpacing(10)

        hint = qw.QLabel(hint_text)
        hint.setWordWrap(True)
        summary_layout.addWidget(hint)

        form = qw.QHBoxLayout()
        form.addWidget(qw.QLabel("Модель наушников:"))
        self.headphones_edit = qw.QLineEdit("Walker WBT-83")
        form.addWidget(self.headphones_edit, 1)
        summary_layout.addLayout(form)

        self.start_test_button = qw.QPushButton("Начать тест частот (L/R)")
        self.start_test_button.setMinimumHeight(46)
        self.start_test_button.setStyleSheet(
            "font-size: 15px; font-weight: bold; background-color: #2563eb; color: #ffffff;"
        )
        self.start_test_button.clicked.connect(lambda: self.start_test())
        summary_layout.addWidget(self.start_test_button)

        self.status_label = qw.QLabel(
            "Эквалайзер пока плоский (0.0 дБ). Запустите тест частот или перейдите к шагу 2."
        )
        self.status_label.setWordWrap(True)
        summary_layout.addWidget(self.status_label)

        self.eq_table = qw.QTableWidget(len(DEFAULT_BANDS_HZ), 3)
        self.eq_table.setHorizontalHeaderLabels(["Частота (Гц)", "Левое (дБ)", "Правое (дБ)"])
        self.eq_table.setEditTriggers(qw.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.eq_table.horizontalHeader().setSectionResizeMode(
            qw.QHeaderView.ResizeMode.Stretch
        )
        summary_layout.addWidget(self.eq_table, 1)

        # Page 1: reused sequential tone-sweep TestView.
        self.test_view = TestView(self.audio_backend)
        self.test_view.test_completed.connect(self._on_test_completed)
        self.test_view.test_aborted.connect(self._on_test_aborted)

        self.inner_stack.addWidget(summary_page)
        self.inner_stack.addWidget(self.test_view)

        zero_map = {band: 0.0 for band in DEFAULT_BANDS_HZ}
        self.set_measured_eq(zero_map, zero_map, measured=False)

    def headphones_model(self) -> str:
        return self.headphones_edit.text().strip() or "Walker WBT-83"

    def set_headphones_model(self, model: str) -> None:
        self.headphones_edit.setText(model.strip() or "Walker WBT-83")

    def start_test(
        self,
        *,
        config: ToneSweepConfig | None = None,
        auto_play: bool = True,
    ) -> None:
        """Start the embedded sequential L/R tone sweep."""
        settings = SessionSettings(
            headphones_model=self.headphones_model(),
            ear_mode="separate",
            bands_hz=list(DEFAULT_BANDS_HZ),
            telephone_filter_300_3400hz=False,
            separate_voice_staircases=False,
        )
        self.inner_stack.setCurrentWidget(self.test_view)
        self.test_view.start_tone_session(settings, config=config, auto_play=auto_play)

    def abort_if_running(self) -> None:
        """Abort active tone test if currently running."""
        if self.test_view.tone_session is not None:
            self.test_view.abort_session()
        self.inner_stack.setCurrentIndex(0)

    def is_testing(self) -> bool:
        return self.inner_stack.currentWidget() is self.test_view

    def set_measured_eq(
        self,
        eq_left_db: dict[int, float],
        eq_right_db: dict[int, float],
        *,
        measured: bool = True,
    ) -> None:
        """Update the 6-band L/R EQ summary table."""
        for row, freq in enumerate(DEFAULT_BANDS_HZ):
            left_val = float(eq_left_db.get(freq, 0.0))
            right_val = float(eq_right_db.get(freq, 0.0))
            for col, text in enumerate(
                (str(freq), f"{left_val:+.1f}" if left_val else "0.0",
                 f"{right_val:+.1f}" if right_val else "0.0")
            ):
                item = qw.QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.eq_table.setItem(row, col, item)
        if measured:
            self.start_test_button.setText("Повторить тест частот (L/R)")
            self.status_label.setText(
                "Замер L/R выполнен по 6 полосам (500–6000 Гц). "
                "Можно перейти к шагу 2 «Речевая доводка»."
            )

    def _on_test_completed(self, profile: HearingProfile) -> None:
        self.inner_stack.setCurrentIndex(0)
        self.profile_measured.emit(profile)

    def _on_test_aborted(self) -> None:
        self.inner_stack.setCurrentIndex(0)
        self.status_label.setText("Тест частот прерван. Вы можете повторить его или перейти далее.")
