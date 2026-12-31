"""User-managed list widget for applications tracked by WASAPI call auto-detection."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6 import QtWidgets as qw
from PySide6.QtCore import Signal

from speechclarity.domain.call_level import WatchedCallApp
from speechclarity.ui.theme import TEXT_MUTED

_FLOW_ITEMS: tuple[tuple[str, str], ...] = (
    ("Микрофон", "capture"),
    ("Любой звук", "any"),
)


class WatchedCallAppsWidget(qw.QWidget):
    """Compact list of watched call applications with trigger-flow selector and add controls."""

    add_app_requested = Signal(str, str)  # (process_name, display_name)
    remove_app_requested = Signal(str)  # process_name
    flow_changed = Signal(str, str)  # (process_name, trigger_flow)
    refresh_audio_apps_requested = Signal()

    def __init__(self, parent: qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._rows_widgets: list[qw.QWidget] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = qw.QVBoxLayout(self)
        root.setContentsMargins(18, 2, 0, 2)
        root.setSpacing(6)

        self.empty_label = qw.QLabel(
            "Список пуст. Добавьте приложения (например, Mango Office, MAX, браузер), "
            "чтобы отслеживать их аудиопоток."
        )
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        root.addWidget(self.empty_label)

        self._rows_container = qw.QWidget(self)
        self.rows_layout = qw.QVBoxLayout(self._rows_container)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(4)
        root.addWidget(self._rows_container)

        add_row = qw.QHBoxLayout()
        add_row.setSpacing(6)

        self.available_apps_combo = qw.QComboBox()
        self.available_apps_combo.setMinimumWidth(160)
        add_row.addWidget(self.available_apps_combo, 1)

        self.add_detected_button = qw.QPushButton("Добавить")
        self.add_detected_button.setProperty("variant", "quiet")
        self.add_detected_button.clicked.connect(self._on_add_selected_clicked)
        add_row.addWidget(self.add_detected_button)

        self.refresh_apps_button = qw.QPushButton("Обновить")
        self.refresh_apps_button.setProperty("variant", "quiet")
        self.refresh_apps_button.clicked.connect(self.refresh_audio_apps_requested.emit)
        add_row.addWidget(self.refresh_apps_button)

        self.browse_exe_button = qw.QPushButton("Выбрать .exe…")
        self.browse_exe_button.setProperty("variant", "quiet")
        self.browse_exe_button.clicked.connect(self._on_browse_exe_clicked)
        add_row.addWidget(self.browse_exe_button)

        root.addLayout(add_row)
        self.set_available_audio_apps([])

    def set_watched_apps(self, apps: Sequence[WatchedCallApp]) -> None:
        """Rebuild the watched application rows without triggering change signals."""
        while self.rows_layout.count():
            item = self.rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._rows_widgets.clear()

        has_apps = bool(apps)
        self.empty_label.setVisible(not has_apps)
        self._rows_container.setVisible(has_apps)

        for app in apps:
            row_widget = qw.QWidget(self._rows_container)
            row = qw.QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)

            label_text = (
                f"{app.display_name} ({app.process_name})"
                if app.display_name.lower() != app.process_name.lower()
                else app.process_name
            )
            lbl = qw.QLabel(label_text)
            lbl.setStyleSheet("font-size: 12px;")
            row.addWidget(lbl, 1)

            combo = qw.QComboBox()
            combo.blockSignals(True)
            for title, value in _FLOW_ITEMS:
                combo.addItem(title, value)
            idx = combo.findData(app.trigger_flow)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)
            proc = app.process_name
            combo.currentIndexChanged.connect(
                lambda _i, p=proc, cb=combo: self.flow_changed.emit(p, str(cb.currentData()))
            )
            row.addWidget(combo)

            rm_btn = qw.QPushButton("Удалить")
            rm_btn.setProperty("variant", "danger_quiet")
            rm_btn.setToolTip(f"Удалить {app.display_name}")
            rm_btn.clicked.connect(lambda _c=False, p=proc: self.remove_app_requested.emit(p))
            row.addWidget(rm_btn)

            self.rows_layout.addWidget(row_widget)
            self._rows_widgets.append(row_widget)

    def set_available_audio_apps(self, processes: Sequence[str]) -> None:
        """Populate the dropdown of processes currently registered in the Windows audio mixer."""
        current = self.available_apps_combo.currentData()
        self.available_apps_combo.blockSignals(True)
        self.available_apps_combo.clear()
        items = [Path(p.strip()).name for p in processes if p.strip()]
        if items:
            for name in items:
                self.available_apps_combo.addItem(name, name)
            idx = self.available_apps_combo.findData(current)
            self.available_apps_combo.setCurrentIndex(idx if idx >= 0 else 0)
        else:
            self.available_apps_combo.addItem("Нет новых аудиоприложений", "")
        self.available_apps_combo.blockSignals(False)
        self.add_detected_button.setEnabled(bool(items) and self.available_apps_combo.isEnabled())

    def set_controls_enabled(self, enabled: bool) -> None:
        """Enable or disable interactive controls (synced with auto-detect checkbox)."""
        flag = bool(enabled)
        self._rows_container.setEnabled(flag)
        self.available_apps_combo.setEnabled(flag)
        self.refresh_apps_button.setEnabled(flag)
        self.browse_exe_button.setEnabled(flag)
        has_choice = bool(self.available_apps_combo.currentData())
        self.add_detected_button.setEnabled(flag and has_choice)

    def _on_add_selected_clicked(self) -> None:
        proc = str(self.available_apps_combo.currentData() or "").strip()
        if not proc:
            return
        self.add_app_requested.emit(proc, Path(proc).stem)

    def _on_browse_exe_clicked(self) -> None:
        path_str, _ = qw.QFileDialog.getOpenFileName(
            self,
            "Выберите исполняемый файл приложения",
            "",
            "Программы (*.exe)",
        )
        if not path_str:
            return
        exe = Path(path_str)
        self.add_app_requested.emit(str(exe), exe.stem)
