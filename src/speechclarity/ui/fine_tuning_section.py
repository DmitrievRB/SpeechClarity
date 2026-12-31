"""Collapsible fine-tuning section (3 parameter sliders + 7-band L/R EQ)."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.rnnoise import RnnoiseStatus
from speechclarity.ui.eq_faders_widget import EqFadersWidget
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class FineTuningSection(qw.QWidget):
    """Collapsed-by-default advanced controls: clarity, dynamic boost, volume, RNNoise, and EQ."""

    params_changed = Signal(float, float, float)
    eq_changed = Signal(object, object)
    rnnoise_toggled = Signal(bool)

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        self.toggle_button = qw.QPushButton("▸ Тонкая настройка")
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.setProperty("variant", "quiet")
        self.toggle_button.setStyleSheet("text-align: left; padding: 6px 10px;")
        self.toggle_button.toggled.connect(self._on_toggled)
        root.addWidget(self.toggle_button)

        self.container = qw.QWidget()
        self.container.setVisible(False)
        lay = qw.QVBoxLayout(self.container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        self.sliders_container = qw.QWidget()
        row = qw.QHBoxLayout(self.sliders_container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        self.clarity_slider, self.clarity_value_label = self._make_card(row, "Чёткость", 0, 20)
        self.dynamic_slider, self.dynamic_value_label = self._make_card(row, "Динамика", 0, 20)
        self.volume_slider, self.volume_value_label = self._make_card(row, "Громкость", -36, 24)
        lay.addWidget(self.sliders_container)

        self.eq_widget = EqFadersWidget()
        self.eq_widget.eq_changed.connect(self.eq_changed.emit)
        lay.addWidget(self.eq_widget)

        rn_card = qw.QFrame()
        rn_card.setProperty("card", True)
        rn_lay = qw.QHBoxLayout(rn_card)
        rn_lay.setContentsMargins(16, 10, 16, 10)
        rn_lay.setSpacing(10)
        self.rnnoise_checkbox = qw.QCheckBox("Шумоподавление речи собеседника (RNNoise)")
        self.rnnoise_checkbox.toggled.connect(self.rnnoise_toggled.emit)
        rn_lay.addWidget(self.rnnoise_checkbox)
        rn_lay.addStretch(1)
        self.rnnoise_status_label = qw.QLabel("Проверка доступности…")
        self.rnnoise_status_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        rn_lay.addWidget(self.rnnoise_status_label)
        lay.addWidget(rn_card)
        root.addWidget(self.container)

        self.sliders_opacity = qw.QGraphicsOpacityEffect(self.sliders_container)
        self.sliders_container.setGraphicsEffect(self.sliders_opacity)
        self.eq_opacity = qw.QGraphicsOpacityEffect(self.eq_widget)
        self.eq_widget.setGraphicsEffect(self.eq_opacity)

    def _make_card(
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
        slider.valueChanged.connect(self._emit_params)
        lay.addWidget(slider)
        row.addWidget(card, 1)
        return slider, val_lbl

    def _on_toggled(self, expanded: bool) -> None:
        self.container.setVisible(expanded)
        self.toggle_button.setText("▾ Тонкая настройка" if expanded else "▸ Тонкая настройка")

    def _emit_params(self, _tick: int) -> None:
        self.params_changed.emit(
            round(self.clarity_slider.value() * 0.5, 1),
            round(self.dynamic_slider.value() * 0.5, 1),
            round(self.volume_slider.value() * 0.5, 1),
        )

    def apply_settings(self, s: SoundEnhancerSettings) -> None:
        for widget, val in (
            (self.clarity_slider, int(round(s.clarity * 2.0))),
            (self.dynamic_slider, int(round(s.dynamic_boost * 2.0))),
            (self.volume_slider, int(round(s.volume_db * 2.0))),
        ):
            widget.blockSignals(True)
            widget.setValue(val)
            widget.blockSignals(False)
        self.refresh_labels(s)
        self.eq_widget.set_gains(s.eq_left_db, s.eq_right_db, emit=False)
        self.rnnoise_checkbox.blockSignals(True)
        self.rnnoise_checkbox.setChecked(bool(s.rnnoise_enabled))
        self.rnnoise_checkbox.blockSignals(False)

    def set_rnnoise_status(self, status: RnnoiseStatus) -> None:
        """Update RNNoise toggle honestly based on library availability and CPU guard."""
        self.rnnoise_checkbox.blockSignals(True)
        self.rnnoise_checkbox.setEnabled(bool(status.available))
        self.rnnoise_checkbox.setChecked(bool(status.available and status.enabled))
        self.rnnoise_checkbox.blockSignals(False)
        self.rnnoise_checkbox.setToolTip(status.reason)
        self.rnnoise_status_label.setText(status.reason)
        color = CYAN if status.active else ("#fcd34d" if status.cpu_overloaded else TEXT_MUTED)
        self.rnnoise_status_label.setStyleSheet(f"color: {color}; font-size: 11px;")

    def set_enabled_opacity(self, enabled: bool) -> None:
        opacity = 1.0 if enabled else 0.55
        self.sliders_opacity.setOpacity(opacity)
        self.eq_opacity.setOpacity(opacity)

    def refresh_labels(self, s: SoundEnhancerSettings) -> None:
        self.clarity_value_label.setText(f"{int(round(s.clarity * 10))}%")
        self.dynamic_value_label.setText(f"{int(round(s.dynamic_boost * 10))}%")
        self.volume_value_label.setText(
            f"{s.volume_db:+.1f} дБ" if s.volume_db != 0.0 else "0.0 дБ"
        )
