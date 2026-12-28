"""Minimalist Cyan 'Control Center' main view (Variant 2)."""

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
from speechclarity.ui.enhancer_summary import load_active_enhancer_settings
from speechclarity.ui.eq_faders_widget import EqFadersWidget
from speechclarity.ui.hero_banner_widget import HeroPowerBannerWidget
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class SoundControlView(qw.QWidget):
    """Centered minimalist console: power lamp, 3 sliders, and L/R EQ faders."""

    open_wizard_requested = Signal()
    open_details_requested = Signal()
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
        self._stream_status_text = ""
        self._stream_status_color = TEXT_MUTED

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
        outer = qw.QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 24)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        container = qw.QWidget()
        container.setMaximumWidth(740)
        root = qw.QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # Top utility bar: test trigger + details button.
        top_row = qw.QHBoxLayout()
        self.wizard_button = qw.QPushButton("Пройти тест слуха")
        self.wizard_button.setProperty("variant", "accent_outline")
        self.wizard_button.setMinimumHeight(38)
        self.wizard_button.clicked.connect(self.open_wizard_requested.emit)
        top_row.addWidget(self.wizard_button)
        top_row.addStretch(1)

        self.details_button = qw.QPushButton("⚙ Подробности")
        self.details_button.setMinimumHeight(38)
        self.details_button.clicked.connect(self.open_details_requested.emit)
        top_row.addWidget(self.details_button)
        root.addLayout(top_row)

        # Interactive hero banner: left waveform cable status, right headphones power toggle.
        self.hero_banner = HeroPowerBannerWidget()
        self.power_button = self.hero_banner.power_button
        self.stream_status_label = self.hero_banner.stream_status_label
        self.headphones_label = self.hero_banner.headphones_label
        self.power_button.toggled.connect(self._on_power_toggled)
        root.addWidget(self.hero_banner)

        # Three primary slider cards in one row.
        self.sliders_container = qw.QWidget()
        sliders_row = qw.QHBoxLayout(self.sliders_container)
        sliders_row.setContentsMargins(0, 0, 0, 0)
        sliders_row.setSpacing(14)

        self.clarity_slider, self.clarity_value_label = self._make_slider_card(
            sliders_row, "Чёткость", 0, 20
        )
        self.dynamic_slider, self.dynamic_value_label = self._make_slider_card(
            sliders_row, "Динамика", 0, 20
        )
        self.volume_slider, self.volume_value_label = self._make_slider_card(
            sliders_row, "Громкость", -36, 24
        )
        root.addWidget(self.sliders_container)

        # Minimalist L/R EQ faders card (no graph, no linked mode).
        self.eq_widget = EqFadersWidget()
        self.eq_widget.eq_changed.connect(self._on_eq_changed)
        root.addWidget(self.eq_widget)

        self._sliders_opacity = qw.QGraphicsOpacityEffect(self.sliders_container)
        self.sliders_container.setGraphicsEffect(self._sliders_opacity)
        self._eq_opacity = qw.QGraphicsOpacityEffect(self.eq_widget)
        self.eq_widget.setGraphicsEffect(self._eq_opacity)

        outer.addWidget(container)

    def _make_slider_card(
        self, row: qw.QHBoxLayout, title: str, lo: int, hi: int
    ) -> tuple[qw.QSlider, qw.QLabel]:
        card = qw.QFrame()
        card.setProperty("card", True)
        lay = qw.QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        head = qw.QHBoxLayout()
        title_lbl = qw.QLabel(title)
        title_lbl.setStyleSheet("font-size: 13px; font-weight: 600;")
        head.addWidget(title_lbl)
        head.addStretch(1)

        val_lbl = qw.QLabel("")
        val_lbl.setStyleSheet(
            f"color: {CYAN}; font-family: Consolas, monospace; font-size: 12px; font-weight: 700;"
        )
        head.addWidget(val_lbl)
        lay.addLayout(head)

        slider = qw.QSlider(Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setSingleStep(1)
        slider.setPageStep(2)
        slider.valueChanged.connect(self._on_param_slider_changed)
        lay.addWidget(slider)

        row.addWidget(card, 1)
        return slider, val_lbl

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def set_live_stream(self, live_stream: LiveAudioStream | None) -> None:
        self.live_stream = live_stream
        self._refresh_stream_status()

    def headphones_model(self) -> str:
        return self.settings.headphones_model.strip() or "Walker WBT-83"

    def set_headphones_model(self, model: str) -> None:
        clean = model.strip() or "Walker WBT-83"
        if clean == self.settings.headphones_model:
            return
        self._commit(self.settings.model_copy(update={"headphones_model": clean}))
        self._refresh_stream_status()

    def stream_status(self) -> tuple[str, str]:
        return self._stream_status_text, self._stream_status_color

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
        self.settings_changed.emit(self.settings)

    def reset_to_defaults(self) -> None:
        """Reset EQ and all three enhancement sliders to 0 while keeping power & headphones."""
        zeros = {band: 0.0 for band in self.settings.eq_left_db}
        updated = self.settings.model_copy(
            update={
                "eq_left_db": dict(zeros),
                "eq_right_db": dict(zeros),
                "clarity": 0.0,
                "dynamic_boost": 0.0,
                "volume_db": 0.0,
            }
        )
        self._apply_settings_to_widgets(updated)
        self._commit(updated)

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
        if self.live_stream is not None and self.live_stream.is_running:
            self.live_stream.stop()
        self._refresh_stream_status()

    def _apply_settings_to_widgets(self, s: SoundEnhancerSettings) -> None:
        for widget, val in (
            (self.power_button, s.enabled),
            (self.clarity_slider, int(round(s.clarity * 2.0))),
            (self.dynamic_slider, int(round(s.dynamic_boost * 2.0))),
            (self.volume_slider, int(round(s.volume_db * 2.0))),
        ):
            widget.blockSignals(True)
            if isinstance(widget, qw.QPushButton):
                widget.setChecked(val)
            else:
                widget.setValue(val)
            widget.blockSignals(False)
        self._style_power_button(s.enabled)
        self._refresh_labels(s)
        self.eq_widget.set_gains(s.eq_left_db, s.eq_right_db, emit=False)

    def _style_power_button(self, enabled: bool) -> None:
        self.hero_banner.set_enabled_state(enabled)
        opacity = 1.0 if enabled else 0.55
        self._sliders_opacity.setOpacity(opacity)
        self._eq_opacity.setOpacity(opacity)

    def _refresh_labels(self, s: SoundEnhancerSettings) -> None:
        self.clarity_value_label.setText(f"{int(round(s.clarity * 10))}%")
        self.dynamic_value_label.setText(f"{int(round(s.dynamic_boost * 10))}%")
        self.volume_value_label.setText(
            f"{s.volume_db:+.1f} дБ" if s.volume_db != 0.0 else "0.0 дБ"
        )

    def _refresh_stream_status(self, *, override: str | None = None) -> None:
        active_out: str | None = None
        if override:
            text, color = override, "#fcd34d"
        elif self.live_stream is None:
            text, color = texts.VBCABLE_FALLBACK_TEXT, TEXT_MUTED
        elif self.live_stream.is_running:
            in_name = getattr(self.live_stream, "active_input_name", None) or "VB-Cable"
            active_out = getattr(self.live_stream, "active_output_name", None)
            text, color = in_name, CYAN
        elif self.live_stream.using_fallback:
            err = self.live_stream.last_error or texts.VBCABLE_FALLBACK_TEXT
            text, color = f"Безопасный режим: {err}", "#fcd34d"
        else:
            text, color = "На паузе", TEXT_MUTED
        self._stream_status_text = text
        self._stream_status_color = color
        self.hero_banner.set_cable_status(text, color)
        self.hero_banner.set_headphones_text(
            active_out or self.headphones_model(), self.settings.enabled
        )

    def _commit(self, updated: SoundEnhancerSettings) -> None:
        self.settings = updated
        self._refresh_labels(updated)
        updated.save_json(self.enhancer_path)
        if self.live_stream is not None:
            self.live_stream.update_settings(updated)
        self.settings_changed.emit(updated)

    def _on_power_toggled(self, enabled: bool) -> None:
        self._style_power_button(enabled)
        self._commit(self.settings.model_copy(update={"enabled": enabled}))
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
