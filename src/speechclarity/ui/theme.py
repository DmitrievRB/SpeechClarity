"""Unified dark Cyan visual theme for all SpeechClarity screens."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

BG_DARK = "#0b1220"
BG_DEEP = "#090f1a"
BG_CARD = "#0f172a"
BG_INPUT = "#0b1324"
BG_BUTTON = "#111c30"

BORDER = "#1e293b"
BORDER_HOVER = "#334155"

CYAN = "#22d3ee"
CYAN_STRONG = "#06b6d4"
CYAN_HOVER = "#38bdf8"
CYAN_DARK = "#083344"
CYAN_SOFT_TEXT = "#a5f3fc"

TEAL = "#2dd4bf"
TEAL_DARK = "#042f2e"

TEXT = "#f1f5f9"
TEXT_MUTED = "#cbd5e1"
DANGER = "#fb7185"
DANGER_HOVER = "#fda4af"


def build_cyan_stylesheet() -> str:
    """Return the application-wide dark Cyan Qt stylesheet."""
    return f"""
    QMainWindow, QWidget {{
        background-color: {BG_DARK};
        color: {TEXT};
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 13px;
    }}
    QLabel {{
        background: transparent;
    }}
    QFrame[card="true"] {{
        background-color: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 14px;
    }}
    QFrame[segmented="true"] {{
        background-color: {BG_DEEP};
        border: 1px solid {BORDER};
        border-radius: 10px;
    }}
    QGroupBox {{
        background-color: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 14px;
        margin-top: 10px;
        padding: 12px;
        font-weight: 600;
        color: {TEXT_MUTED};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
        color: {CYAN};
    }}
    QPushButton {{
        background-color: {BG_BUTTON};
        color: {TEXT};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 7px 14px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {BORDER};
        border-color: {CYAN};
    }}
    QPushButton:pressed {{
        background-color: {BG_DEEP};
    }}
    QPushButton:disabled {{
        color: #94a3b8;
        border-color: {BORDER};
        background-color: {BG_DEEP};
    }}
    QPushButton[variant="primary"] {{
        background-color: {CYAN_STRONG};
        color: {CYAN_DARK};
        border: 1px solid {CYAN};
        font-weight: 700;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {CYAN};
        border-color: #67e8f9;
    }}
    QPushButton[variant="power_toggle"] {{
        background-color: {BG_BUTTON};
        color: {TEXT};
        border: 1px solid {BORDER_HOVER};
        border-radius: 12px;
        font-size: 14px;
        font-weight: 700;
        padding: 8px 16px;
    }}
    QPushButton[variant="power_toggle"]:checked {{
        background-color: {CYAN_STRONG};
        color: {CYAN_DARK};
        border: 1px solid {CYAN};
    }}
    QPushButton[variant="hold_bypass"] {{
        background-color: {BG_BUTTON};
        color: {TEXT};
        border: 1px solid {BORDER_HOVER};
        border-radius: 12px;
        font-size: 13px;
        font-weight: 600;
        padding: 8px 14px;
    }}
    QPushButton[variant="hold_bypass"][holding="true"] {{
        background-color: #78350f;
        color: #fef3c7;
        border: 1px solid #f59e0b;
    }}
    QPushButton[variant="call_toggle"] {{
        background-color: {BG_BUTTON};
        color: {TEXT};
        border: 1px solid {BORDER_HOVER};
        border-radius: 12px;
        font-size: 13px;
        font-weight: 600;
        padding: 8px 14px;
    }}
    QPushButton[variant="call_toggle"]:checked {{
        background-color: #0f766e;
        color: #ccfbf1;
        border: 1px solid {TEAL};
    }}
    QPushButton[variant="accent_outline"] {{
        background-color: rgba(6, 182, 212, 0.14);
        color: {CYAN_SOFT_TEXT};
        border: 1px solid rgba(34, 211, 238, 0.45);
    }}
    QPushButton[variant="accent_outline"]:hover {{
        background-color: rgba(6, 182, 212, 0.24);
        border-color: {CYAN};
    }}
    QPushButton[variant="quiet"] {{
        background-color: transparent;
        color: {TEXT_MUTED};
        border: none;
        font-weight: 500;
    }}
    QPushButton[variant="quiet"]:hover {{
        color: {TEXT};
        background-color: rgba(30, 41, 59, 0.5);
    }}
    QPushButton[variant="danger_quiet"] {{
        background-color: transparent;
        color: {DANGER};
        border: none;
        font-weight: 600;
    }}
    QPushButton[variant="danger_quiet"]:hover {{
        color: {DANGER_HOVER};
        background-color: rgba(251, 113, 133, 0.1);
    }}
    QPushButton[segment="left"], QPushButton[segment="right"], QPushButton[segment="toggle"] {{
        background-color: transparent;
        color: {TEXT_MUTED};
        border: none;
        border-radius: 8px;
        padding: 6px 14px;
        font-weight: 600;
    }}
    QPushButton[segment="left"]:hover, QPushButton[segment="right"]:hover,
    QPushButton[segment="toggle"]:hover {{
        color: {TEXT};
        background-color: rgba(30, 41, 59, 0.55);
    }}
    QPushButton[segment="left"]:checked {{
        background-color: {CYAN_STRONG};
        color: {CYAN_DARK};
        font-weight: 700;
    }}
    QPushButton[segment="right"]:checked {{
        background-color: {TEAL};
        color: {TEAL_DARK};
        font-weight: 700;
    }}
    QPushButton[segment="toggle"]:checked {{
        background-color: {CYAN_STRONG};
        color: {CYAN_DARK};
        font-weight: 700;
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        border-radius: 3px;
        background: {BORDER};
    }}
    QSlider::sub-page:horizontal {{
        height: 6px;
        border-radius: 3px;
        background: {CYAN_STRONG};
    }}
    QSlider::handle:horizontal {{
        width: 16px;
        height: 16px;
        margin: -5px 0;
        border-radius: 8px;
        background: {CYAN};
        border: 2px solid {CYAN_DARK};
    }}
    QSlider::handle:horizontal:hover {{
        background: #67e8f9;
    }}
    QSlider::groove:vertical {{
        width: 6px;
        border-radius: 3px;
        background: {BORDER};
    }}
    QSlider::add-page:vertical {{
        width: 6px;
        border-radius: 3px;
        background: {CYAN_STRONG};
    }}
    QSlider::handle:vertical {{
        width: 16px;
        height: 16px;
        margin: 0 -5px;
        border-radius: 8px;
        background: {CYAN};
        border: 2px solid {CYAN_DARK};
    }}
    QSlider::handle:vertical:hover {{
        background: #67e8f9;
    }}
    QSlider[ear="right"]::add-page:vertical {{
        background: {TEAL};
    }}
    QSlider[ear="right"]::handle:vertical {{
        background: {TEAL};
        border: 2px solid {TEAL_DARK};
    }}
    QProgressBar {{
        background-color: {BORDER};
        border: none;
        border-radius: 3px;
        color: {TEXT};
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {CYAN};
        border-radius: 3px;
    }}
    QComboBox {{
        background-color: {BG_INPUT};
        color: {TEXT};
        border: 1px solid {BORDER_HOVER};
        border-radius: 8px;
        padding: 6px 10px;
    }}
    QComboBox:hover, QComboBox:focus {{
        border-color: {CYAN};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {BG_CARD};
        color: {TEXT};
        border: 1px solid {BORDER_HOVER};
        selection-background-color: {CYAN_DARK};
        selection-color: {CYAN_SOFT_TEXT};
    }}
    QCheckBox, QRadioButton {{
        color: {TEXT};
        spacing: 8px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {BORDER_HOVER};
        background-color: {BG_INPUT};
    }}
    QCheckBox::indicator:checked {{
        background-color: {CYAN_STRONG};
        border-color: {CYAN};
    }}
    QRadioButton::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 8px;
        border: 1px solid {BORDER_HOVER};
        background-color: {BG_INPUT};
    }}
    QRadioButton::indicator:checked {{
        background-color: {CYAN};
        border: 3px solid {CYAN_DARK};
    }}
    """


def apply_cyan_theme(app: QApplication) -> None:
    """Apply the dark Cyan palette and stylesheet to the QApplication."""
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG_DARK))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(BG_INPUT))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(BG_CARD))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(BG_BUTTON))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(CYAN_STRONG))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(CYAN_DARK))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_MUTED))
    app.setPalette(palette)
    app.setStyleSheet(build_cyan_stylesheet())
