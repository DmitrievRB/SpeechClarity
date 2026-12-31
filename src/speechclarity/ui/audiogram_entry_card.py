"""Manual doctor audiogram entry card for DetailsView (half-gain L/R calculation)."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.config import DEFAULT_BANDS_HZ
from speechclarity.core.tone_math import half_gain_from_loss_db
from speechclarity.ui.theme import CYAN, TEAL, TEXT_MUTED

_BAND_SHORT_LABELS: dict[int, str] = {
    500: "500 Гц",
    1000: "1 кГц",
    2000: "2 кГц",
    3000: "3 кГц",
    4000: "4 кГц",
    6000: "6 кГц",
    8000: "8 кГц",
}


class AudiogramEntryCard(qw.QFrame):
    """Per-frequency dB HL manual entry grid computing a half-gain EQ profile."""

    audiogram_applied = Signal(object, object)

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        self.left_inputs: dict[int, qw.QSpinBox] = {}
        self.right_inputs: dict[int, qw.QSpinBox] = {}
        self._build_ui()
        self._refresh_preview()

    def _build_ui(self) -> None:
        layout = qw.QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)

        title = qw.QLabel("АУДИОГРАММА ВРАЧА (РУЧНОЙ ВВОД)")
        title.setStyleSheet(
            f"color: {CYAN}; font-size: 12px; font-weight: 700; letter-spacing: 1px;"
        )
        layout.addWidget(title)

        hint = qw.QLabel(
            "Введите пороги слуха из бланка врача (дБ HL) для левого и правого уха. "
            "Профиль рассчитается как половина потери (half-gain) без искусственного завала."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        layout.addWidget(hint)

        grid = qw.QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        corner = qw.QLabel("Ухо / Гц")
        corner.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        grid.addWidget(corner, 0, 0)

        left_lbl = qw.QLabel("Левое")
        left_lbl.setStyleSheet(f"color: {CYAN}; font-size: 12px; font-weight: 700;")
        grid.addWidget(left_lbl, 1, 0)

        right_lbl = qw.QLabel("Правое")
        right_lbl.setStyleSheet(f"color: {TEAL}; font-size: 12px; font-weight: 700;")
        grid.addWidget(right_lbl, 2, 0)

        for col, band_hz in enumerate(DEFAULT_BANDS_HZ, start=1):
            freq_lbl = qw.QLabel(_BAND_SHORT_LABELS.get(band_hz, str(band_hz)))
            freq_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            freq_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;")
            grid.addWidget(freq_lbl, 0, col)

            l_spin = self._make_spin()
            r_spin = self._make_spin()
            self.left_inputs[band_hz] = l_spin
            self.right_inputs[band_hz] = r_spin
            grid.addWidget(l_spin, 1, col)
            grid.addWidget(r_spin, 2, col)

        layout.addLayout(grid)

        self.preview_label = qw.QLabel("")
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: Consolas, monospace; font-size: 11px;"
        )
        layout.addWidget(self.preview_label)

        actions = qw.QHBoxLayout()
        self.clear_button = qw.QPushButton("Очистить в 0")
        self.clear_button.setProperty("variant", "quiet")
        self.clear_button.clicked.connect(self.clear_values)
        actions.addWidget(self.clear_button)
        actions.addStretch(1)

        self.apply_button = qw.QPushButton("Рассчитать и применить")
        self.apply_button.setProperty("variant", "accent_outline")
        self.apply_button.clicked.connect(self._on_apply_clicked)
        actions.addWidget(self.apply_button)
        layout.addLayout(actions)

        self.status_label = qw.QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {CYAN}; font-size: 12px;")
        self.status_label.setVisible(False)
        layout.addWidget(self.status_label)

    def _make_spin(self) -> qw.QSpinBox:
        spin = qw.QSpinBox()
        spin.setRange(-10, 100)
        spin.setSingleStep(5)
        spin.setValue(0)
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spin.setMinimumWidth(56)
        spin.setToolTip("Порог слуха в дБ HL (0 = норма)")
        spin.valueChanged.connect(lambda _v: self._refresh_preview())
        return spin

    def values_hl(self) -> tuple[dict[int, float], dict[int, float]]:
        """Return (left_hl_db, right_hl_db) entered by the user."""
        left = {b: float(self.left_inputs[b].value()) for b in DEFAULT_BANDS_HZ}
        right = {b: float(self.right_inputs[b].value()) for b in DEFAULT_BANDS_HZ}
        return left, right

    def set_values_hl(
        self,
        left_hl_db: dict[int, float],
        right_hl_db: dict[int, float],
    ) -> None:
        """Populate spinboxes programmatically."""
        for band_hz in DEFAULT_BANDS_HZ:
            self.left_inputs[band_hz].blockSignals(True)
            self.right_inputs[band_hz].blockSignals(True)
            self.left_inputs[band_hz].setValue(int(round(left_hl_db.get(band_hz, 0.0))))
            self.right_inputs[band_hz].setValue(int(round(right_hl_db.get(band_hz, 0.0))))
            self.left_inputs[band_hz].blockSignals(False)
            self.right_inputs[band_hz].blockSignals(False)
        self._refresh_preview()

    def clear_values(self) -> None:
        self.set_values_hl({}, {})
        self.status_label.setVisible(False)

    def show_applied_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))

    def _refresh_preview(self) -> None:
        left, right = self.values_hl()
        l_gains = ", ".join(f"{half_gain_from_loss_db(left[b]):+.1f}" for b in DEFAULT_BANDS_HZ)
        r_gains = ", ".join(f"{half_gain_from_loss_db(right[b]):+.1f}" for b in DEFAULT_BANDS_HZ)
        self.preview_label.setText(f"Расчёт half-gain (дБ)\nL: {l_gains}\nR: {r_gains}")

    def _on_apply_clicked(self) -> None:
        left, right = self.values_hl()
        self.audiogram_applied.emit(left, right)
