"""Reusable interactive audition step for Clarity, Dynamic Boost, and Volume."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings, Stimulus
from speechclarity.ui.audio_helpers import (
    PreviewMatchMode,
    list_preview_stimuli,
    render_enhancer_preview,
)


def _match_mode_description(mode: PreviewMatchMode) -> str:
    if mode == "midband":
        return (
            "Честное сравнение: выровнена середина (300–2000 Гц), "
            "поэтому подъём ВЧ от «Чёткости» слышен напрямую."
        )
    if mode == "peak_loud":
        return (
            "Честное сравнение: выровнены громкие пики (90%), "
            "поэтому подъём тихих согласных и тихой речи слышен напрямую."
        )
    if mode == "rms":
        return "Честное сравнение: громкость «После» автоматически выровнена к «До»."
    return "Прямое сравнение громкости: выходной уровень меняется в реальных дБ."


def _match_mode_short_label(mode: PreviewMatchMode, volume_db: float) -> str:
    if mode == "midband":
        return "выровнена середина 300–2000 Гц"
    if mode == "peak_loud":
        return "выровнены громкие пики (90%)"
    if mode == "rms":
        return "RMS выровнен"
    return f"выход {volume_db:+.1f} дБ"


class EnhancerStepWidget(qw.QWidget):
    """Slider + balanced male/female phrase selector + honest Before/After player."""

    value_changed = Signal(float)

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        settings_provider: Callable[[], SoundEnhancerSettings],
        baseline_settings_provider: Callable[[], SoundEnhancerSettings] | None = None,
        before_label: str = "До (без коррекции)",
        after_label: str = "После (с настройками)",
        title: str,
        hint_text: str,
        param_label: str,
        min_value: float,
        max_value: float,
        initial_value: float = 0.0,
        step_size: float = 0.5,
        unit_fmt: str = "{value:.1f} / 10",
        match_rms: bool = True,
        match_mode: PreviewMatchMode | None = None,
        stimuli_provider: Callable[[StimulusRepository | None], list[Stimulus]] | None = None,
        audio_preprocessor: Callable[[np.ndarray, int], np.ndarray] | None = None,
        show_gender_shortcuts: bool = False,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self._settings_provider = settings_provider
        self._baseline_settings_provider = baseline_settings_provider
        self._stimuli_provider = stimuli_provider
        self._audio_preprocessor = audio_preprocessor
        self._before_label = before_label
        self._after_label = after_label
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.step_size = float(step_size)
        self._unit_fmt = unit_fmt
        self.match_mode: PreviewMatchMode = (
            match_mode if match_mode is not None else ("rms" if match_rms else "none")
        )
        self.match_rms = self.match_mode != "none"
        self._show_gender_shortcuts = show_gender_shortcuts
        self._preview_active = False
        self._listened_by_gender: dict[str, set[str]] = {"female": set(), "male": set()}
        self._stim_genders: dict[str, str] = {}
        self.last_rendered_audio: np.ndarray | None = None

        self._build_ui(title=title, hint_text=hint_text, param_label=param_label)
        self.set_repository(repository)
        self.set_value(initial_value, emit=False)

    def _build_ui(self, *, title: str, hint_text: str, param_label: str) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(12)

        heading = qw.QLabel(title)
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")
        root.addWidget(heading)

        hint = qw.QLabel(hint_text)
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.rms_mode_label = qw.QLabel(_match_mode_description(self.match_mode))
        self.rms_mode_label.setWordWrap(True)
        self.rms_mode_label.setStyleSheet("color: #93c5fd; font-size: 13px;")
        root.addWidget(self.rms_mode_label)

        slider_group = qw.QGroupBox(param_label)
        slider_layout = qw.QHBoxLayout(slider_group)
        self.slider = qw.QSlider(Qt.Orientation.Horizontal)
        steps = int(round((self.max_value - self.min_value) / self.step_size))
        self.slider.setRange(0, steps)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(1, int(round(1.0 / self.step_size))))
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.value_label = qw.QLabel()
        self.value_label.setMinimumWidth(96)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        slider_layout.addWidget(self.slider, 1)
        slider_layout.addWidget(self.value_label)
        root.addWidget(slider_group)

        phrase_group = qw.QGroupBox("Контрольные фразы (мужские и женские голоса)")
        phrase_layout = qw.QVBoxLayout(phrase_group)
        combo_row = qw.QHBoxLayout()
        self.prev_phrase_button = qw.QPushButton("◀ Пред.")
        self.preview_combo = qw.QComboBox()
        self.preview_combo.currentIndexChanged.connect(self._on_phrase_changed)
        self.next_phrase_button = qw.QPushButton("След. ▶")
        self.prev_phrase_button.clicked.connect(lambda: self._step_phrase(-1))
        self.next_phrase_button.clicked.connect(lambda: self._step_phrase(1))
        combo_row.addWidget(self.prev_phrase_button)
        combo_row.addWidget(self.preview_combo, 1)
        combo_row.addWidget(self.next_phrase_button)
        phrase_layout.addLayout(combo_row)

        if self._show_gender_shortcuts:
            gender_row = qw.QHBoxLayout()
            self.pick_female_button = qw.QPushButton("Следующая женская фраза")
            self.pick_male_button = qw.QPushButton("Следующая мужская фраза")
            self.pick_female_button.clicked.connect(lambda: self.select_next_by_gender("female"))
            self.pick_male_button.clicked.connect(lambda: self.select_next_by_gender("male"))
            gender_row.addWidget(self.pick_female_button)
            gender_row.addWidget(self.pick_male_button)
            phrase_layout.addLayout(gender_row)

        self.listened_label = qw.QLabel("")
        self.listened_label.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        phrase_layout.addWidget(self.listened_label)
        root.addWidget(phrase_group)

        mode_row = qw.QHBoxLayout()
        self.before_radio = qw.QRadioButton(self._before_label)
        self.after_radio = qw.QRadioButton(self._after_label)
        self.after_radio.setChecked(True)
        self.before_radio.toggled.connect(self._on_mode_toggled)
        mode_row.addWidget(self.before_radio)
        mode_row.addWidget(self.after_radio)
        mode_row.addStretch(1)
        root.addLayout(mode_row)

        btn_row = qw.QHBoxLayout()
        self.play_button = qw.QPushButton("Воспроизвести")
        self.play_button.setMinimumHeight(42)
        self.stop_button = qw.QPushButton("Стоп")
        self.stop_button.setMinimumHeight(42)
        self.play_button.clicked.connect(lambda: self.play_preview(blocking=False))
        self.stop_button.clicked.connect(self.stop_preview)
        btn_row.addWidget(self.play_button, 1)
        btn_row.addWidget(self.stop_button)
        root.addLayout(btn_row)

        self.status_label = qw.QLabel("Выберите фразу и нажмите «Воспроизвести».")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)
        root.addStretch(1)

    def value(self) -> float:
        raw = self.min_value + self.slider.value() * self.step_size
        return round(min(self.max_value, max(self.min_value, raw)), 2)

    def set_value(self, value: float, *, emit: bool = False) -> None:
        clamped = min(self.max_value, max(self.min_value, float(value)))
        tick = int(round((clamped - self.min_value) / self.step_size))
        if not emit:
            self.slider.blockSignals(True)
        self.slider.setValue(tick)
        if not emit:
            self.slider.blockSignals(False)
        self._update_value_label(self.value())

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        self.preview_combo.blockSignals(True)
        self.preview_combo.clear()
        self._stim_genders.clear()
        provider = self._stimuli_provider or list_preview_stimuli
        for stim in provider(repository):
            tag = "Жен." if stim.voice_gender == "female" else "Муж."
            if stim.test_type in ("minimal_pair", "logatome") and stim.freq_band_hz:
                label = f"[{tag}, {stim.freq_band_hz} Гц] {stim.text}"
            else:
                label = f"[{tag}] {stim.text}"
            self.preview_combo.addItem(label, stim.id)
            self._stim_genders[stim.id] = stim.voice_gender
        self.preview_combo.blockSignals(False)
        self._refresh_listened_label()

    def set_correction_enabled(self, enabled: bool) -> None:
        (self.after_radio if enabled else self.before_radio).setChecked(True)

    def is_correction_enabled(self) -> bool:
        return self.after_radio.isChecked()

    def listened_gender_counts(self) -> dict[str, int]:
        return {g: len(ids) for g, ids in self._listened_by_gender.items()}

    def select_next_by_gender(self, gender: str) -> bool:
        count = self.preview_combo.count()
        if count == 0:
            return False
        start = self.preview_combo.currentIndex()
        for offset in range(1, count + 1):
            idx = (start + offset) % count
            stim_id = self.preview_combo.itemData(idx)
            if isinstance(stim_id, str) and self._stim_genders.get(stim_id) == gender:
                self.preview_combo.setCurrentIndex(idx)
                return True
        return False

    def play_preview(self, *, blocking: bool = False) -> bool:
        raw_mono, sr, stim_id = self._load_selected_mono()
        if raw_mono is None:
            self.status_label.setText("Нет доступных контрольных фраз в аудиобазе.")
            return False
        mono = (
            self._audio_preprocessor(raw_mono, sr)
            if self._audio_preprocessor is not None
            else raw_mono
        )
        self.audio_backend.stop()
        corrected = self.is_correction_enabled()
        settings = self._settings_provider()
        # render_enhancer_preview always pans mono to stereo (N, 2) before apply_enhancer,
        # so independent L/R EQ filters (_sos_left / _sos_right) are always applied.
        if corrected:
            rendered = render_enhancer_preview(
                mono,
                settings,
                corrected=True,
                match_mode=self.match_mode,
                sample_rate_hz=sr,
            )
            mode_txt = self._after_label
        elif self._baseline_settings_provider is not None:
            rendered = render_enhancer_preview(
                mono,
                self._baseline_settings_provider(),
                corrected=True,
                match_mode=self.match_mode,
                sample_rate_hz=sr,
            )
            mode_txt = self._before_label
        else:
            rendered = render_enhancer_preview(
                mono,
                settings,
                corrected=False,
                match_mode=self.match_mode,
                sample_rate_hz=sr,
            )
            mode_txt = self._before_label
        self.last_rendered_audio = rendered
        self.audio_backend.play(rendered, sample_rate_hz=sr, blocking=blocking)
        self._preview_active = not blocking
        if stim_id and stim_id in self._stim_genders:
            self._listened_by_gender[self._stim_genders[stim_id]].add(stim_id)
            self._refresh_listened_label()
        mode_note = _match_mode_short_label(self.match_mode, settings.volume_db)
        self.status_label.setText(f"Воспроизведение: {mode_txt} • {mode_note}")
        return True

    def stop_preview(self) -> None:
        self._preview_active = False
        self.audio_backend.stop()
        self.status_label.setText("Воспроизведение остановлено.")

    def _load_selected_mono(self) -> tuple[np.ndarray | None, int, str | None]:
        if self.repository is None:
            return None, SAMPLE_RATE_HZ, None
        stim_id = self.preview_combo.currentData()
        if not isinstance(stim_id, str) or not stim_id:
            return None, self.repository.sample_rate_hz, None
        return self.repository.load_audio(stim_id), self.repository.sample_rate_hz, stim_id

    def _step_phrase(self, delta: int) -> None:
        count = self.preview_combo.count()
        if count == 0:
            return
        self.preview_combo.setCurrentIndex((self.preview_combo.currentIndex() + delta) % count)

    def _on_phrase_changed(self, _index: int) -> None:
        if self._preview_active:
            self.play_preview(blocking=False)

    def _on_slider_changed(self, _tick: int) -> None:
        val = self.value()
        self._update_value_label(val)
        self.value_changed.emit(val)
        if self._preview_active and self.is_correction_enabled() and not self.slider.isSliderDown():
            self.play_preview(blocking=False)

    def _on_slider_released(self) -> None:
        if self._preview_active and self.is_correction_enabled():
            self.play_preview(blocking=False)

    def _on_mode_toggled(self) -> None:
        self.slider.setEnabled(self.is_correction_enabled())
        if self._preview_active:
            self.play_preview(blocking=False)

    def _update_value_label(self, value: float) -> None:
        self.value_label.setText(self._unit_fmt.format(value=value))

    def _refresh_listened_label(self) -> None:
        avail_f = sum(1 for g in self._stim_genders.values() if g == "female")
        avail_m = sum(1 for g in self._stim_genders.values() if g == "male")
        heard_f = len(self._listened_by_gender["female"])
        heard_m = len(self._listened_by_gender["male"])
        self.listened_label.setText(
            f"Прослушано: {heard_f} жен. / {heard_m} муж. "
            f"(доступно в списке: {avail_f} жен. / {avail_m} муж.)"
        )
