"""Report view: speech audiogram, Before/After player, FXSound table, exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import RESULTS_DIR, SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import HearingProfile
from speechclarity.export import (
    build_fxsound_table,
    export_equalizer_apo,
    export_fxsound_table,
    export_profile_csv,
    export_profile_json,
)
from speechclarity.ui.audio_helpers import list_preview_stimuli, render_before_after_audio
from speechclarity.ui.audiogram_widget import AudiogramWidget
from speechclarity.ui.texts import AUDIOGRAM_HINT, BEFORE_AFTER_HINT, EXPORT_HINT


class ReportView(qw.QWidget):
    """Displays audiogram chart, Before/After preview player, FXSound table, and exports."""

    new_test_requested = Signal()

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        results_dir: Path = RESULTS_DIR,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self.results_dir = Path(results_dir)
        self.profile: HearingProfile | None = None
        self._preview_active = False

        self._build_ui()
        self._populate_previews()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(10)

        self.summary_label = qw.QLabel("Профиль слуха не загружен.")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)
        root.addWidget(self._build_chart_group())

        middle_row = qw.QHBoxLayout()
        middle_row.addWidget(self._build_player_group(), 1)
        middle_row.addWidget(self._build_fxsound_group(), 1)
        root.addLayout(middle_row)
        root.addWidget(self._build_export_group())

    def _build_chart_group(self) -> qw.QGroupBox:
        group = qw.QGroupBox("Речевая аудиограмма (250 Гц – 8 кГц)")
        layout = qw.QVBoxLayout(group)
        ctrl_row = qw.QHBoxLayout()
        ctrl_row.addWidget(qw.QLabel("Показатель:"))
        self.metric_combo = qw.QComboBox()
        self.metric_combo.addItem("Порог различения (дБ)", "threshold")
        self.metric_combo.addItem("Рекомендуемая коррекция EQ (дБ)", "gain")
        self.metric_combo.setCurrentIndex(1)
        self.metric_combo.currentIndexChanged.connect(self._refresh_plot)
        ctrl_row.addWidget(self.metric_combo)
        ctrl_row.addStretch(1)
        hint = qw.QLabel(AUDIOGRAM_HINT)
        hint.setWordWrap(True)
        ctrl_row.addWidget(hint, 2)
        layout.addLayout(ctrl_row)

        self.plot_widget = AudiogramWidget()
        layout.addWidget(self.plot_widget)
        return group

    def _build_player_group(self) -> qw.QGroupBox:
        group = qw.QGroupBox("Плеер «До / После» (preview)")
        layout = qw.QVBoxLayout(group)
        hint = qw.QLabel(BEFORE_AFTER_HINT)
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.preview_combo = qw.QComboBox()
        layout.addWidget(self.preview_combo)

        mode_row = qw.QHBoxLayout()
        self.before_radio = qw.QRadioButton("Без коррекции (До)")
        self.after_radio = qw.QRadioButton("С рассчитанным профилем (После)")
        self.before_radio.setChecked(True)
        self.before_radio.toggled.connect(self._on_mode_toggled)
        mode_row.addWidget(self.before_radio)
        mode_row.addWidget(self.after_radio)
        layout.addLayout(mode_row)

        btns = qw.QHBoxLayout()
        self.preview_play_button = qw.QPushButton("Воспроизвести")
        self.preview_stop_button = qw.QPushButton("Стоп")
        self.preview_play_button.clicked.connect(lambda: self.play_preview(blocking=False))
        self.preview_stop_button.clicked.connect(self.stop_preview)
        btns.addWidget(self.preview_play_button)
        btns.addWidget(self.preview_stop_button)
        layout.addLayout(btns)

        self.player_status_label = qw.QLabel("Выберите фрагмент и режим прослушивания.")
        layout.addWidget(self.player_status_label)
        layout.addStretch(1)
        return group

    def _build_fxsound_group(self) -> qw.QGroupBox:
        group = qw.QGroupBox("Таблица значений (Гц → дБ) для FXSound")
        layout = qw.QVBoxLayout(group)
        self.fxsound_table = qw.QTableWidget(0, 4)
        self.fxsound_table.setHorizontalHeaderLabels(
            ["Частота (Гц)", "Общий EQ (дБ)", "Левое (дБ)", "Правое (дБ)"]
        )
        self.fxsound_table.setEditTriggers(qw.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.fxsound_table.horizontalHeader().setSectionResizeMode(
            qw.QHeaderView.ResizeMode.Stretch
        )
        layout.addWidget(self.fxsound_table)
        return group

    def _build_export_group(self) -> qw.QGroupBox:
        group = qw.QGroupBox("Экспорт результатов")
        layout = qw.QVBoxLayout(group)
        hint = qw.QLabel(EXPORT_HINT)
        hint.setWordWrap(True)
        layout.addWidget(hint)

        btns = qw.QHBoxLayout()
        self.export_json_btn = qw.QPushButton("JSON")
        self.export_csv_btn = qw.QPushButton("CSV")
        self.export_apo_btn = qw.QPushButton("Equalizer APO")
        self.export_fxsound_btn = qw.QPushButton("Таблица FXSound")
        self.export_all_btn = qw.QPushButton("Экспортировать всё")
        self.new_test_button = qw.QPushButton("Новый тест")

        for btn, handler in (
            (self.export_json_btn, self.export_json),
            (self.export_csv_btn, self.export_csv),
            (self.export_apo_btn, self.export_eq_apo),
            (self.export_fxsound_btn, self.export_fxsound),
            (self.export_all_btn, self.export_all),
        ):
            btn.clicked.connect(handler)
            btns.addWidget(btn)
        self.new_test_button.clicked.connect(self._on_new_test)
        btns.addStretch(1)
        btns.addWidget(self.new_test_button)
        layout.addLayout(btns)

        self.export_status_label = qw.QLabel("")
        self.export_status_label.setWordWrap(True)
        layout.addWidget(self.export_status_label)
        return group

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        self._populate_previews()

    def set_profile(self, profile: HearingProfile) -> None:
        self.profile = profile
        ear_txt = (
            "левое и правое ухо"
            if profile.settings.ear_mode == "separate"
            else "оба уха"
        )
        parts = [
            f"Наушники: {profile.headphones_model}",
            f"Проверено полос: {len(profile.bands)} ({ear_txt})",
        ]
        if profile.metrics.din_srt_db_snr is not None:
            parts.append(f"DIN SRT: {profile.metrics.din_srt_db_snr:.1f} дБ SNR")
        self.summary_label.setText(" | ".join(parts))
        self._refresh_plot()
        self._refresh_fxsound_table()

    def set_correction_enabled(self, enabled: bool) -> None:
        (self.after_radio if enabled else self.before_radio).setChecked(True)

    def is_correction_enabled(self) -> bool:
        return self.after_radio.isChecked()

    def play_preview(self, *, blocking: bool = False) -> bool:
        mono, sr = self._load_selected_preview_mono()
        if mono is None:
            self.player_status_label.setText("Нет доступных preview-фрагментов в аудиобазе.")
            return False
        self.audio_backend.stop()
        corrected = self.is_correction_enabled()
        stereo = render_before_after_audio(
            mono, self.profile, corrected=corrected, sample_rate_hz=sr
        )
        self.audio_backend.play(stereo, sample_rate_hz=sr, blocking=blocking)
        self._preview_active = not blocking
        mode_text = "С рассчитанным профилем (После)" if corrected else "Без коррекции (До)"
        self.player_status_label.setText(f"Воспроизведение: {mode_text}")
        return True

    def stop_preview(self) -> None:
        self._preview_active = False
        self.audio_backend.stop()
        self.player_status_label.setText("Воспроизведение остановлено.")

    def export_json(self) -> Path | None:
        return self._run_export("JSON", export_profile_json)

    def export_csv(self) -> Path | None:
        return self._run_export("CSV", export_profile_csv)

    def export_eq_apo(self) -> Path | None:
        return self._run_export("Equalizer APO", export_equalizer_apo)

    def export_fxsound(self) -> Path | None:
        return self._run_export("FXSound", export_fxsound_table)

    def export_all(self) -> list[Path]:
        if self.profile is None:
            return []
        paths = [
            export_profile_json(self.profile, self.results_dir),
            export_profile_csv(self.profile, self.results_dir),
            export_equalizer_apo(self.profile, self.results_dir),
            export_fxsound_table(self.profile, self.results_dir),
        ]
        names = ", ".join(p.name for p in paths)
        self.export_status_label.setText(f"Сохранено в {self.results_dir}: {names}")
        return paths

    def _run_export(self, label: str, fn) -> Path | None:
        if self.profile is None:
            return None
        path = fn(self.profile, self.results_dir)
        self.export_status_label.setText(f"Экспорт {label}: {path}")
        return path

    def _populate_previews(self) -> None:
        self.preview_combo.clear()
        for stim in list_preview_stimuli(self.repository):
            gender = "Жен." if stim.voice_gender == "female" else "Муж."
            self.preview_combo.addItem(f"[{gender}] {stim.text}", stim.id)

    def _load_selected_preview_mono(self) -> tuple[np.ndarray | None, int]:
        if self.repository is None:
            return None, SAMPLE_RATE_HZ
        stim_id = self.preview_combo.currentData()
        if not isinstance(stim_id, str) or not stim_id:
            return None, self.repository.sample_rate_hz
        return self.repository.load_audio(stim_id), self.repository.sample_rate_hz

    def _on_mode_toggled(self) -> None:
        if self._preview_active:
            self.play_preview(blocking=False)

    def _refresh_plot(self) -> None:
        use_gain = self.metric_combo.currentData() == "gain"
        self.plot_widget.plot_profile(self.profile, use_gain=use_gain)

    def _refresh_fxsound_table(self) -> None:
        self.fxsound_table.setRowCount(0)
        if self.profile is None:
            return
        rows = build_fxsound_table(self.profile)
        self.fxsound_table.setRowCount(len(rows))
        for idx, row in enumerate(rows):
            values = [
                str(row.freq_hz),
                f"{row.gain_db:+.1f}" if row.gain_db else "0.0",
                f"{row.left_gain_db:+.1f}" if row.left_gain_db is not None else "—",
                f"{row.right_gain_db:+.1f}" if row.right_gain_db is not None else "—",
            ]
            for col, text in enumerate(values):
                item = qw.QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.fxsound_table.setItem(idx, col, item)

    def _on_new_test(self) -> None:
        self.stop_preview()
        self.new_test_requested.emit()
