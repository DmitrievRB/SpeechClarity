"""Minimalist 7-band vertical L/R EQ faders without graph or linked mode."""

from __future__ import annotations

from typing import Literal

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.config import DEFAULT_BANDS_HZ
from speechclarity.ui.theme import CYAN, TEAL, TEXT_MUTED

EqEar = Literal["left", "right"]

_FREQ_LABELS: tuple[tuple[int, str], ...] = (
    (500, "500"),
    (1000, "1k"),
    (2000, "2k"),
    (3000, "3k"),
    (4000, "4k"),
    (6000, "6k"),
    (8000, "8k"),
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


class EqFadersWidget(qw.QFrame):
    """7-band vertical EQ sliders with strictly separate Left / Right ear views."""

    # Use object so Shiboken preserves Python dict[int, float] keys without QVariantMap coercion.
    eq_changed = Signal(object, object)

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        self._left_db: dict[int, float] = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        self._right_db: dict[int, float] = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        self._mode: EqEar = "left"
        self.sliders: dict[int, qw.QSlider] = {}
        self.value_labels: dict[int, qw.QLabel] = {}
        self._build_ui()
        self._refresh_view()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        top = qw.QHBoxLayout()
        seg = qw.QFrame()
        seg.setProperty("segmented", True)
        seg_layout = qw.QHBoxLayout(seg)
        seg_layout.setContentsMargins(3, 3, 3, 3)
        seg_layout.setSpacing(3)

        self.left_button = qw.QPushButton("Левое ухо")
        self.left_button.setCheckable(True)
        self.left_button.setProperty("segment", "left")
        self.right_button = qw.QPushButton("Правое ухо")
        self.right_button.setCheckable(True)
        self.right_button.setProperty("segment", "right")

        self._ear_group = qw.QButtonGroup(self)
        self._ear_group.setExclusive(True)
        self._ear_group.addButton(self.left_button)
        self._ear_group.addButton(self.right_button)
        self.left_button.setChecked(True)
        self.left_button.clicked.connect(lambda: self.set_mode("left"))
        self.right_button.clicked.connect(lambda: self.set_mode("right"))

        seg_layout.addWidget(self.left_button)
        seg_layout.addWidget(self.right_button)
        top.addWidget(seg)
        top.addStretch(1)

        self.caption_label = qw.QLabel("Эквалайзер (дБ)")
        self.caption_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        top.addWidget(self.caption_label)
        root.addLayout(top)

        faders = qw.QHBoxLayout()
        faders.setSpacing(12)
        for freq_hz, label in _FREQ_LABELS:
            col = qw.QVBoxLayout()
            col.setSpacing(6)
            col.setAlignment(Qt.AlignmentFlag.AlignHCenter)

            val_lbl = qw.QLabel("0.0")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            val_lbl.setMinimumWidth(42)
            col.addWidget(val_lbl)

            slider = qw.QSlider(Qt.Orientation.Vertical)
            slider.setRange(_SLIDER_MIN_TICK, _SLIDER_MAX_TICK)
            slider.setSingleStep(1)
            slider.setPageStep(2)
            slider.setMinimumHeight(132)
            slider.setProperty("ear", "left")
            slider.valueChanged.connect(
                lambda tick, f=freq_hz: self._on_slider_changed(f, tick)
            )
            col.addWidget(slider, alignment=Qt.AlignmentFlag.AlignHCenter)

            freq_lbl = qw.QLabel(label)
            freq_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            freq_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
            col.addWidget(freq_lbl)

            self.value_labels[freq_hz] = val_lbl
            self.sliders[freq_hz] = slider
            faders.addLayout(col, 1)
        root.addLayout(faders)

    def mode(self) -> EqEar:
        return self._mode

    def set_mode(self, ear: EqEar) -> None:
        if ear not in ("left", "right"):
            return
        self._mode = ear
        btn = self.left_button if ear == "left" else self.right_button
        btn.blockSignals(True)
        btn.setChecked(True)
        btn.blockSignals(False)
        self._refresh_view()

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
        self._refresh_view()
        if emit:
            self.eq_changed.emit(dict(self._left_db), dict(self._right_db))

    def reset_all(self, *, emit: bool = True) -> None:
        self._left_db = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        self._right_db = {b: 0.0 for b in DEFAULT_BANDS_HZ}
        self._refresh_view()
        if emit:
            self.eq_changed.emit(dict(self._left_db), dict(self._right_db))

    def _active_map(self) -> dict[int, float]:
        return self._left_db if self._mode == "left" else self._right_db

    def _on_slider_changed(self, freq_hz: int, tick: int) -> None:
        db = _tick_to_db(tick)
        self._active_map()[freq_hz] = db
        self.value_labels[freq_hz].setText(f"{db:+.1f}" if db != 0.0 else "0.0")
        self.eq_changed.emit(dict(self._left_db), dict(self._right_db))

    def _refresh_view(self) -> None:
        active = self._active_map()
        accent = CYAN if self._mode == "left" else TEAL
        for freq_hz in DEFAULT_BANDS_HZ:
            db = active[freq_hz]
            slider = self.sliders[freq_hz]
            slider.blockSignals(True)
            slider.setValue(_db_to_tick(db))
            slider.setProperty("ear", self._mode)
            slider.style().unpolish(slider)
            slider.style().polish(slider)
            slider.blockSignals(False)

            lbl = self.value_labels[freq_hz]
            lbl.setText(f"{db:+.1f}" if db != 0.0 else "0.0")
            lbl.setStyleSheet(
                f"color: {accent}; font-family: Consolas, monospace; "
                "font-size: 12px; font-weight: 600;"
            )
