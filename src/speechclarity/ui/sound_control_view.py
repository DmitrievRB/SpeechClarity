"""FXSound-style main Sound Control view with live VB-Cable toggle and 6-band EQ."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.config import RESULTS_DIR
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.ui import texts
from speechclarity.ui.enhancer_summary import (
    format_applied_banner,
    format_enhancer_summary,
    load_active_enhancer_settings,
)
from speechclarity.ui.eq_curve_widget import EqCurveWidget
from speechclarity.ui.preview_bar_widget import PreviewBarWidget

_HL_BOX = "QGroupBox { border: 2px solid #10b981; border-radius: 6px; }"


class SoundControlView(qw.QWidget):
    """FXSound-style control console backed by active_enhancer.json and LiveAudioStream."""

    open_wizard_requested = Signal()
    open_report_requested = Signal()
    settings_changed = Signal(object)

    def __init__(
        self,
        repository: StimulusRepository | None,
        audio_backend: AudioBackend,
        *,
        live_stream: LiveAudioStream | None = None,
        results_dir: Path = RESULTS_DIR,
        enhancer_path: Path | None = None,
        initial_state: tuple[SoundEnhancerSettings, bool, str | None] | None = None,
        parent: qw.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repository = repository
        self.audio_backend = audio_backend
        self.live_stream = live_stream
        self.results_dir = Path(results_dir)
        self.enhancer_path = (
            Path(enhancer_path) if enhancer_path else self.results_dir / ACTIVE_ENHANCER_FILENAME
        )
        self._highlighted = False

        loaded, from_disk, warn = (
            initial_state
            if initial_state is not None
            else load_active_enhancer_settings(self.enhancer_path)
        )
        self.settings: SoundEnhancerSettings = loaded.model_copy(deep=True)
        self.loaded_from_disk = from_disk
        self.load_warning = warn

        self._build_ui()
        self._apply_settings_to_widgets(self.settings)
        self._refresh_stream_status(override=warn)

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(10)

        top = qw.QHBoxLayout()
        self.power_button = qw.QPushButton()
        self.power_button.setCheckable(True)
        self.power_button.setMinimumSize(132, 54)
        self.power_button.toggled.connect(self._on_power_toggled)
        top.addWidget(self.power_button)

        meta = qw.QVBoxLayout()
        meta.addWidget(qw.QLabel(texts.SOUND_CONTROL_HINT))
        hp_row = qw.QHBoxLayout()
        hp_row.addWidget(qw.QLabel("Наушники:"))
        self.headphones_combo = qw.QComboBox()
        self.headphones_combo.setEditable(True)
        self.headphones_combo.addItems(texts.HEADPHONE_PRESETS)
        self.headphones_combo.currentTextChanged.connect(self._on_headphones_changed)
        self.wizard_button = qw.QPushButton("5-этапный тест")
        self.wizard_button.setStyleSheet(
            "font-weight: bold; background-color: #2563eb; color: #fff; padding: 6px 12px;"
        )
        self.wizard_button.clicked.connect(self.open_wizard_requested.emit)
        self.report_button = qw.QPushButton("Отчёт / экспорт")
        self.report_button.clicked.connect(self.open_report_requested.emit)
        hp_row.addWidget(self.headphones_combo, 1)
        hp_row.addWidget(self.wizard_button)
        hp_row.addWidget(self.report_button)
        meta.addLayout(hp_row)
        self.stream_status_label = qw.QLabel("")
        self.stream_status_label.setWordWrap(True)
        meta.addWidget(self.stream_status_label)
        top.addLayout(meta, 1)
        root.addLayout(top)

        banner_row = qw.QHBoxLayout()
        self.applied_banner = qw.QLabel("")
        self.applied_banner.setWordWrap(True)
        self.applied_banner.setStyleSheet(
            "background-color: #064e3b; color: #d1fae5; border: 1px solid #10b981; "
            "padding: 7px 10px; border-radius: 6px; font-weight: bold;"
        )
        self.dismiss_banner_button = qw.QPushButton("×")
        self.dismiss_banner_button.setFixedWidth(28)
        self.dismiss_banner_button.clicked.connect(self.clear_highlight)
        self.applied_banner.setVisible(False)
        self.dismiss_banner_button.setVisible(False)
        banner_row.addWidget(self.applied_banner, 1)
        banner_row.addWidget(self.dismiss_banner_button)
        root.addLayout(banner_row)

        self.sliders_group = qw.QGroupBox("Основные регуляторы")
        grid = qw.QGridLayout(self.sliders_group)
        self.clarity_slider, self.clarity_value_label = self._add_slider(grid, 0, "Чёткость", 0, 20)
        self.dynamic_slider, self.dynamic_value_label = self._add_slider(
            grid, 1, "Динамическое усиление", 0, 20
        )
        self.volume_slider, self.volume_value_label = self._add_slider(
            grid, 2, "Громкость (дБ)", -36, 24
        )
        root.addWidget(self.sliders_group)

        self.eq_widget = EqCurveWidget()
        self.eq_widget.eq_changed.connect(self._on_eq_changed)
        root.addWidget(self.eq_widget, 1)

        bottom = qw.QHBoxLayout()
        summary_group = qw.QGroupBox("Расшифровка профиля")
        summary_layout = qw.QVBoxLayout(summary_group)
        self.summary_label = qw.QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_layout.addWidget(self.summary_label)
        self.safety_hint_label = qw.QLabel(texts.VOLUME_SAFETY_HINT)
        self.safety_hint_label.setWordWrap(True)
        self.safety_hint_label.setStyleSheet("color: #93c5fd; font-size: 11px;")
        summary_layout.addWidget(self.safety_hint_label)
        bottom.addWidget(summary_group, 3)

        self.preview_bar = PreviewBarWidget(
            self.repository, self.audio_backend, lambda: self.settings
        )
        self.preview_combo = self.preview_bar.preview_combo
        self.before_radio = self.preview_bar.before_radio
        self.after_radio = self.preview_bar.after_radio
        self.play_button = self.preview_bar.play_button
        self.stop_button = self.preview_bar.stop_button
        self.preview_status_label = self.preview_bar.status_label
        bottom.addWidget(self.preview_bar, 2)
        root.addLayout(bottom)

    def _add_slider(
        self, grid: qw.QGridLayout, row: int, title: str, lo: int, hi: int
    ) -> tuple[qw.QSlider, qw.QLabel]:
        grid.addWidget(qw.QLabel(title), row, 0)
        slider = qw.QSlider(Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setSingleStep(1)
        slider.setPageStep(2)
        slider.valueChanged.connect(self._on_param_slider_changed)
        lbl = qw.QLabel("")
        lbl.setMinimumWidth(84)
        lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lbl.setStyleSheet("font-weight: bold;")
        grid.addWidget(slider, row, 1)
        grid.addWidget(lbl, row, 2)
        return slider, lbl

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository
        self.preview_bar.set_repository(repository)

    def set_live_stream(self, live_stream: LiveAudioStream | None) -> None:
        self.live_stream = live_stream
        self._refresh_stream_status()

    def headphones_model(self) -> str:
        return self.headphones_combo.currentText().strip() or "Walker WBT-83"

    def set_settings(
        self, settings: SoundEnhancerSettings, *, save: bool = False, notify_stream: bool = False
    ) -> None:
        self.settings = settings.model_copy(deep=True)
        self._apply_settings_to_widgets(self.settings)
        if notify_stream and self.live_stream is not None:
            self.live_stream.update_settings(self.settings)
        if save:
            self.settings.save_json(self.enhancer_path)
        self._refresh_stream_status()

    def apply_tested_settings(
        self, settings: SoundEnhancerSettings, *, save: bool = False, notify_stream: bool = False
    ) -> None:
        self.set_settings(settings, save=save, notify_stream=notify_stream)
        self._set_highlight(True, format_applied_banner(self.settings))

    def clear_highlight(self) -> None:
        self._set_highlight(False, "")

    def play_preview(self, *, blocking: bool = False) -> bool:
        return self.preview_bar.play(blocking=blocking)

    def stop_preview(self) -> None:
        self.preview_bar.stop()

    def ensure_live_stream_synced(self) -> None:
        """Start or stop live_stream to match current settings.enabled state."""
        if self.live_stream is not None:
            if self.settings.enabled and not self.live_stream.is_running:
                self.live_stream.start()
            elif not self.settings.enabled and self.live_stream.is_running:
                self.live_stream.stop()
        self._refresh_stream_status(
            override=self.load_warning if not self.settings.enabled else None
        )

    def stop_all(self) -> None:
        self.stop_preview()
        if self.live_stream is not None and self.live_stream.is_running:
            self.live_stream.stop()
        self._refresh_stream_status()

    def _apply_settings_to_widgets(self, s: SoundEnhancerSettings) -> None:
        for widget, val in (
            (self.power_button, s.enabled),
            (self.headphones_combo, s.headphones_model),
            (self.clarity_slider, int(round(s.clarity * 2.0))),
            (self.dynamic_slider, int(round(s.dynamic_boost * 2.0))),
            (self.volume_slider, int(round(s.volume_db * 2.0))),
        ):
            widget.blockSignals(True)
            if isinstance(widget, qw.QComboBox):
                widget.setCurrentText(val)
            elif isinstance(widget, qw.QPushButton):
                widget.setChecked(val)
            else:
                widget.setValue(val)
            widget.blockSignals(False)
        self._style_power_button(s.enabled)
        self._refresh_labels(s)
        self.eq_widget.set_gains(s.eq_left_db, s.eq_right_db, emit=False)

    def _style_power_button(self, enabled: bool) -> None:
        bg, fg, label = ("#16a34a", "#fff", "ВКЛ\n(Нажать — Выкл)") if enabled else (
            "#3f3f46", "#e4e4e7", "ВЫКЛ\n(Нажать — Вкл)"
        )
        self.power_button.setText(label)
        self.power_button.setStyleSheet(
            f"font-size: 15px; font-weight: bold; background-color: {bg}; "
            f"color: {fg}; border-radius: 10px; padding: 6px;"
        )

    def _set_highlight(self, active: bool, banner_text: str) -> None:
        self._highlighted = active
        self.eq_widget.set_highlighted(active)
        self.sliders_group.setStyleSheet(_HL_BOX if active else "")
        self.applied_banner.setText(banner_text)
        show = active and bool(banner_text)
        self.applied_banner.setVisible(show)
        self.dismiss_banner_button.setVisible(show)

    def _refresh_labels(self, s: SoundEnhancerSettings) -> None:
        self.clarity_value_label.setText(f"{s.clarity:.1f} / 10")
        self.dynamic_value_label.setText(f"{s.dynamic_boost:.1f} / 10")
        self.volume_value_label.setText(f"{s.volume_db:+.1f} дБ")
        self.summary_label.setText(format_enhancer_summary(s))

    def _refresh_stream_status(self, *, override: str | None = None) -> None:
        if override:
            text, color = override, "#fcd34d"
        elif self.live_stream is None:
            text, color = texts.VBCABLE_FALLBACK_TEXT, "#a1a1aa"
        elif self.live_stream.is_running:
            in_name = getattr(self.live_stream, "active_input_name", None) or "VB-Cable"
            out_name = getattr(self.live_stream, "active_output_name", None)
            text = (
                f"Живой поток активен: {in_name} → {out_name}"
                if out_name
                else f"Живой поток активен: {in_name}"
            )
            color = "#86efac"
        elif self.live_stream.using_fallback:
            err = self.live_stream.last_error or texts.VBCABLE_FALLBACK_TEXT
            text, color = f"Безопасный режим: {err}", "#fcd34d"
        else:
            text = "Живой поток остановлен. Нажмите «Вкл» для запуска обработки через VB-Cable."
            color = "#93c5fd"
        self.stream_status_label.setText(text)
        self.stream_status_label.setStyleSheet(f"color: {color}; font-size: 12px;")

    def _commit(self, updated: SoundEnhancerSettings, *, clear_hl: bool = True) -> None:
        if clear_hl and self._highlighted:
            self.clear_highlight()
        self.settings = updated
        self._refresh_labels(updated)
        updated.save_json(self.enhancer_path)
        if self.live_stream is not None:
            self.live_stream.update_settings(updated)
        self.settings_changed.emit(updated)
        self.preview_bar.refresh_if_active()

    def _on_power_toggled(self, enabled: bool) -> None:
        self._style_power_button(enabled)
        self._commit(self.settings.model_copy(update={"enabled": enabled}), clear_hl=False)
        if self.live_stream is not None:
            if enabled and not self.live_stream.is_running:
                self.live_stream.start()
            elif not enabled and self.live_stream.is_running:
                self.live_stream.stop()
        self._refresh_stream_status()

    def _on_param_slider_changed(self, _tick: int) -> None:
        self._commit(
            self.settings.model_copy(
                update={
                    "clarity": round(self.clarity_slider.value() * 0.5, 1),
                    "dynamic_boost": round(self.dynamic_slider.value() * 0.5, 1),
                    "volume_db": round(self.volume_slider.value() * 0.5, 1),
                }
            )
        )

    def _on_eq_changed(self, left_db: dict[int, float], right_db: dict[int, float]) -> None:
        self._commit(
            self.settings.model_copy(
                update={"eq_left_db": dict(left_db), "eq_right_db": dict(right_db)}
            )
        )

    def _on_headphones_changed(self, _text: str) -> None:
        self._commit(
            self.settings.model_copy(update={"headphones_model": self.headphones_model()}),
            clear_hl=False,
        )
