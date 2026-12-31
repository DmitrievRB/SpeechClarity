"""User-friendly primary control panel for SoundControlView (Stage 20)."""

from __future__ import annotations

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Qt, Signal

from speechclarity.core.sound_profiles import QUICK_PRESETS, SCENARIOS
from speechclarity.domain.models import ScenarioMode, SoundEnhancerSettings
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class SoundControlsPanel(qw.QWidget):
    """Explicit On/Off, Hold-Original A/B, Call button, Strength (0-150%), Scenarios, Presets."""

    power_toggled = Signal(bool)
    hold_pressed = Signal()
    hold_released = Signal()
    call_clicked = Signal()
    strength_changed = Signal(int)
    scenario_selected = Signal(str)
    preset_selected = Signal(str)

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.scenario_buttons: dict[ScenarioMode, qw.QPushButton] = {}
        self.preset_buttons: dict[str, qw.QPushButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # Primary action bar: On/Off + Hold Original A/B + Call button.
        actions = qw.QHBoxLayout()
        actions.setSpacing(10)

        self.power_button = qw.QPushButton("Улучшение звука: ВЫКЛ — Включить")
        self.power_button.setCheckable(True)
        self.power_button.setProperty("variant", "power_toggle")
        self.power_button.setMinimumHeight(46)
        self.power_button.toggled.connect(self.power_toggled.emit)
        actions.addWidget(self.power_button, 2)

        self.hold_original_button = qw.QPushButton("Удерживайте — оригинал (F8)")
        self.hold_original_button.setProperty("variant", "hold_bypass")
        self.hold_original_button.setMinimumHeight(46)
        self.hold_original_button.setToolTip(
            "Зажмите кнопку или клавишу F8, чтобы сравнить с оригинальным звуком без обработки"
        )
        self.hold_original_button.pressed.connect(self.hold_pressed.emit)
        self.hold_original_button.released.connect(self.hold_released.emit)
        actions.addWidget(self.hold_original_button, 2)

        self.call_button = qw.QPushButton("Звонок")
        self.call_button.setCheckable(True)
        self.call_button.setProperty("variant", "call_toggle")
        self.call_button.setMinimumHeight(46)
        self.call_button.setToolTip("Включить или выключить авторегулировку громкости звонка")
        self.call_button.clicked.connect(lambda _c: self.call_clicked.emit())
        actions.addWidget(self.call_button, 1)
        root.addLayout(actions)

        # Main slider card: Correction Strength (0-150%).
        self.strength_card = qw.QFrame()
        self.strength_card.setProperty("card", True)
        str_lay = qw.QVBoxLayout(self.strength_card)
        str_lay.setContentsMargins(16, 14, 16, 14)
        str_lay.setSpacing(8)

        str_head = qw.QHBoxLayout()
        str_title = qw.QLabel("Сила коррекции")
        str_title.setStyleSheet("font-size: 14px; font-weight: 700;")
        str_head.addWidget(str_title)
        str_head.addStretch(1)

        self.strength_value_label = qw.QLabel("100%")
        self.strength_value_label.setStyleSheet(
            f"color: {CYAN}; font-size: 15px; font-weight: 700;"
        )
        str_head.addWidget(self.strength_value_label)
        str_lay.addLayout(str_head)

        self.strength_slider = qw.QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 150)
        self.strength_slider.setSingleStep(5)
        self.strength_slider.setPageStep(10)
        self.strength_slider.setValue(100)
        self.strength_slider.valueChanged.connect(self.strength_changed.emit)
        str_lay.addWidget(self.strength_slider)

        self.strength_hint_label = qw.QLabel(
            "Плавно усиливает или смягчает ваш профиль: 0% — без коррекции, 100% — норма"
        )
        self.strength_hint_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        self.strength_hint_label.setWordWrap(True)
        str_lay.addWidget(self.strength_hint_label)
        root.addWidget(self.strength_card)

        self.strength_opacity = qw.QGraphicsOpacityEffect(self.strength_card)
        self.strength_card.setGraphicsEffect(self.strength_opacity)

        # Scenario selector card.
        scen_card = qw.QFrame()
        scen_card.setProperty("card", True)
        scen_lay = qw.QVBoxLayout(scen_card)
        scen_lay.setContentsMargins(16, 12, 16, 12)
        scen_lay.setSpacing(8)

        scen_head = qw.QHBoxLayout()
        scen_lbl = qw.QLabel("Сценарий прослушивания")
        scen_lbl.setStyleSheet("font-size: 13px; font-weight: 700;")
        scen_head.addWidget(scen_lbl)
        scen_head.addStretch(1)
        self.scenario_desc_label = qw.QLabel("")
        self.scenario_desc_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        scen_head.addWidget(self.scenario_desc_label)
        scen_lay.addLayout(scen_head)

        scen_seg = qw.QFrame()
        scen_seg.setProperty("segmented", True)
        scen_row = qw.QHBoxLayout(scen_seg)
        scen_row.setContentsMargins(4, 4, 4, 4)
        scen_row.setSpacing(4)
        self._scenario_group = qw.QButtonGroup(self)
        self._scenario_group.setExclusive(True)
        for spec in SCENARIOS:
            btn = qw.QPushButton(spec.title)
            btn.setCheckable(True)
            btn.setProperty("segment", "toggle")
            btn.setMinimumHeight(34)
            btn.setToolTip(spec.description)
            btn.clicked.connect(lambda _c, sid=spec.id: self.scenario_selected.emit(sid))
            self._scenario_group.addButton(btn)
            scen_row.addWidget(btn, 1)
            self.scenario_buttons[spec.id] = btn
        scen_lay.addWidget(scen_seg)
        root.addWidget(scen_card)

        # Quick-start presets card (usable without taking the hearing test).
        preset_card = qw.QFrame()
        preset_card.setProperty("card", True)
        preset_lay = qw.QVBoxLayout(preset_card)
        preset_lay.setContentsMargins(16, 12, 16, 12)
        preset_lay.setSpacing(8)

        preset_title = qw.QLabel("Быстрый старт без теста")
        preset_title.setStyleSheet("font-size: 13px; font-weight: 700;")
        preset_lay.addWidget(preset_title)

        preset_row = qw.QHBoxLayout()
        preset_row.setSpacing(8)
        for preset in QUICK_PRESETS:
            btn = qw.QPushButton(preset.title)
            btn.setCheckable(True)
            btn.setProperty("segment", "toggle")
            btn.setMinimumHeight(36)
            btn.setToolTip(preset.description)
            btn.clicked.connect(lambda _c, pid=preset.id: self.preset_selected.emit(pid))
            preset_row.addWidget(btn, 1)
            self.preset_buttons[preset.id] = btn
        preset_lay.addLayout(preset_row)
        root.addWidget(preset_card)

    def set_power_state(self, enabled: bool) -> None:
        self.power_button.blockSignals(True)
        self.power_button.setChecked(enabled)
        self.power_button.blockSignals(False)
        self.power_button.setText(
            "Улучшение звука: ВКЛ" if enabled else "Улучшение звука: ВЫКЛ — Включить"
        )
        self.strength_opacity.setOpacity(1.0 if enabled else 0.55)

    def set_hold_active(self, holding: bool) -> None:
        self.hold_original_button.setProperty("holding", holding)
        self.hold_original_button.setText(
            "Звучит оригинал (отпустите)" if holding else "Удерживайте — оригинал (F8)"
        )
        self.hold_original_button.style().unpolish(self.hold_original_button)
        self.hold_original_button.style().polish(self.hold_original_button)

    def set_call_active(self, active: bool, hotkey_label: str = "") -> None:
        self.call_button.blockSignals(True)
        self.call_button.setChecked(active)
        self.call_button.blockSignals(False)
        self.call_button.setText("Звонок активен" if active else "Звонок")
        if hotkey_label:
            self.call_button.setToolTip(
                f"Автогромкость звонка (горячая клавиша: {hotkey_label})"
            )

    def apply_settings(self, s: SoundEnhancerSettings) -> None:
        self.set_power_state(s.enabled)
        self.strength_slider.blockSignals(True)
        self.strength_slider.setValue(int(s.correction_strength_pct))
        self.strength_slider.blockSignals(False)
        self.strength_value_label.setText(f"{int(s.correction_strength_pct)}%")

        for spec in SCENARIOS:
            btn = self.scenario_buttons[spec.id]
            btn.blockSignals(True)
            btn.setChecked(spec.id == s.scenario)
            btn.blockSignals(False)
            if spec.id == s.scenario:
                self.scenario_desc_label.setText(spec.description)

        for pid, btn in self.preset_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(pid == s.preset_id)
            btn.blockSignals(False)
