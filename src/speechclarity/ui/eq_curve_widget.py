"""Graphic 6-band L/R equalizer with vertical sliders and pyqtgraph response curve."""

from __future__ import annotations

import math
from typing import Literal

import pyqtgraph as pg
from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.config import DEFAULT_BANDS_HZ

EqEditMode = Literal["linked", "left", "right"]

_FREQ_LABELS: tuple[tuple[int, str], ...] = (
    (500, "500"),
    (1000, "1k"),
    (2000, "2k"),
    (3000, "3k"),
    (4000, "4k"),
    (6000, "6k"),
)
_SLIDER_STEP_DB = 0.5
_SLIDER_MIN_TICK = -24  # -12.0 dB
_SLIDER_MAX_TICK = 24  # +12.0 dB


def _clamp_db(value: float) -> float:
    return round(max(-12.0, min(12.0, float(value))), 1)


def _db_to_tick(value: float) -> int:
    return int(round(_clamp_db(value) / _SLIDER_STEP_DB))


def _tick_to_db(tick: int) -> float:
    return _clamp_db(tick * _SLIDER_STEP_DB)


class EqCurveWidget(qw.QGroupBox):
    """6-band vertical EQ sliders (L+R / L / R) paired with a pyqtgraph L/R curve."""

    # Use object so Shiboken preserves Python dict[int, float] keys without QVariantMap coercion.
    eq_changed = Signal(object, object)

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__("Графический эквалайзер (500 Гц – 6 кГц)", parent)
        self._left_db: dict[int, float] = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        self._right_db: dict[int, float] = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        self._mode: EqEditMode = "linked"
        self.sliders: dict[int, qw.QSlider] = {}
        self.value_labels: dict[int, qw.QLabel] = {}
        self._build_ui()
        self._refresh_sliders()
        self._refresh_plot()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setSpacing(8)

        header = qw.QHBoxLayout()
        self.linked_radio = qw.QRadioButton("L + R (вместе)")
        self.left_radio = qw.QRadioButton("Левое (L)")
        self.right_radio = qw.QRadioButton("Правое (R)")
        self.linked_radio.setChecked(True)

        self.mode_group = qw.QButtonGroup(self)
        self.mode_group.addButton(self.linked_radio)
        self.mode_group.addButton(self.left_radio)
        self.mode_group.addButton(self.right_radio)
        self.linked_radio.toggled.connect(lambda on: on and self.set_edit_mode("linked"))
        self.left_radio.toggled.connect(lambda on: on and self.set_edit_mode("left"))
        self.right_radio.toggled.connect(lambda on: on and self.set_edit_mode("right"))

        self.reset_button = qw.QPushButton("Сбросить EQ")
        self.reset_button.clicked.connect(self.reset_eq)

        header.addWidget(self.linked_radio)
        header.addWidget(self.left_radio)
        header.addWidget(self.right_radio)
        header.addStretch(1)
        header.addWidget(self.reset_button)
        root.addLayout(header)

        content = qw.QHBoxLayout()
        content.setSpacing(12)

        sliders_row = qw.QHBoxLayout()
        sliders_row.setSpacing(10)
        for band, short_label in _FREQ_LABELS:
            col = qw.QVBoxLayout()
            col.setSpacing(4)
            val_lbl = qw.QLabel("0.0")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            val_lbl.setMinimumWidth(42)
            val_lbl.setStyleSheet("font-size: 11px; font-weight: bold;")

            slider = qw.QSlider(Qt.Orientation.Vertical)
            slider.setRange(_SLIDER_MIN_TICK, _SLIDER_MAX_TICK)
            slider.setSingleStep(1)
            slider.setPageStep(2)
            slider.setTickPosition(qw.QSlider.TickPosition.TicksBothSides)
            slider.setTickInterval(6)
            slider.setMinimumHeight(150)
            slider.valueChanged.connect(lambda tick, b=band: self._on_slider_moved(b, tick))

            freq_lbl = qw.QLabel(f"{short_label} Гц" if band < 1000 else f"{short_label}")
            freq_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            freq_lbl.setStyleSheet("color: #a1a1aa; font-size: 11px;")

            col.addWidget(val_lbl)
            col.addWidget(slider, 1, Qt.AlignmentFlag.AlignHCenter)
            col.addWidget(freq_lbl)
            sliders_row.addLayout(col)

            self.sliders[band] = slider
            self.value_labels[band] = val_lbl

        content.addLayout(sliders_row)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setMinimumHeight(180)
        self.plot_widget.setBackground("#18181b")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.setLogMode(x=True, y=False)
        self.plot_widget.setYRange(-12.5, 12.5, padding=0.02)
        self.plot_widget.setXRange(math.log10(450.0), math.log10(6600.0), padding=0.03)
        self.plot_widget.setLabel("left", "Усиление", units="дБ")
        self.plot_widget.setLabel("bottom", "Частота", units="Гц")
        self.plot_widget.getAxis("bottom").setTicks(
            [[(math.log10(freq), lbl) for freq, lbl in _FREQ_LABELS]]
        )
        zero_line = pg.InfiniteLine(
            pos=0.0,
            angle=0,
            pen=pg.mkPen(color="#52525b", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot_widget.addItem(zero_line)
        self.plot_widget.addLegend(offset=(8, 8))

        xs = list(DEFAULT_BANDS_HZ)
        zeros = [0.0 for _ in xs]
        self.left_curve = self.plot_widget.plot(
            xs,
            zeros,
            name="Левое (L)",
            pen=pg.mkPen(color="#3b82f6", width=2.5),
            symbol="o",
            symbolSize=7,
            symbolBrush="#3b82f6",
        )
        self.right_curve = self.plot_widget.plot(
            xs,
            zeros,
            name="Правое (R)",
            pen=pg.mkPen(color="#ef4444", width=2.5),
            symbol="s",
            symbolSize=7,
            symbolBrush="#ef4444",
        )
        content.addWidget(self.plot_widget, 1)
        root.addLayout(content)

    def edit_mode(self) -> EqEditMode:
        return self._mode

    def set_edit_mode(self, mode: EqEditMode) -> None:
        self._mode = mode
        target = {
            "linked": self.linked_radio,
            "left": self.left_radio,
            "right": self.right_radio,
        }[mode]
        if not target.isChecked():
            target.blockSignals(True)
            target.setChecked(True)
            target.blockSignals(False)
        self._refresh_sliders()

    def gains(self) -> tuple[dict[int, float], dict[int, float]]:
        return dict(self._left_db), dict(self._right_db)

    def set_gains(
        self,
        left_db: dict[int, float],
        right_db: dict[int, float],
        *,
        emit: bool = False,
    ) -> None:
        self._left_db = {b: _clamp_db(left_db.get(b, 0.0)) for b in DEFAULT_BANDS_HZ}
        self._right_db = {b: _clamp_db(right_db.get(b, 0.0)) for b in DEFAULT_BANDS_HZ}
        self._refresh_sliders()
        self._refresh_plot()
        if emit:
            self.eq_changed.emit(dict(self._left_db), dict(self._right_db))

    def reset_eq(self) -> None:
        if self._mode in ("linked", "left"):
            self._left_db = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        if self._mode in ("linked", "right"):
            self._right_db = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        self._refresh_sliders()
        self._refresh_plot()
        self.eq_changed.emit(dict(self._left_db), dict(self._right_db))

    def set_highlighted(self, active: bool) -> None:
        if active:
            self.setStyleSheet("QGroupBox { border: 2px solid #10b981; border-radius: 6px; }")
        else:
            self.setStyleSheet("")

    def _displayed_value(self, band: int) -> float:
        if self._mode == "left":
            return self._left_db[band]
        if self._mode == "right":
            return self._right_db[band]
        return _clamp_db((self._left_db[band] + self._right_db[band]) * 0.5)

    def _refresh_sliders(self) -> None:
        for band in DEFAULT_BANDS_HZ:
            val = self._displayed_value(band)
            slider = self.sliders[band]
            slider.blockSignals(True)
            slider.setValue(_db_to_tick(val))
            slider.blockSignals(False)
            self.value_labels[band].setText(f"{val:+.1f}" if abs(val) >= 0.05 else "0.0")

    def _refresh_plot(self) -> None:
        xs = list(DEFAULT_BANDS_HZ)
        self.left_curve.setData(xs, [self._left_db[b] for b in xs])
        self.right_curve.setData(xs, [self._right_db[b] for b in xs])

    def _on_slider_moved(self, band: int, tick: int) -> None:
        val = _tick_to_db(tick)
        if self._mode in ("linked", "left"):
            self._left_db[band] = val
        if self._mode in ("linked", "right"):
            self._right_db[band] = val
        self.value_labels[band].setText(f"{val:+.1f}" if abs(val) >= 0.05 else "0.0")
        self._refresh_plot()
        self.eq_changed.emit(dict(self._left_db), dict(self._right_db))
