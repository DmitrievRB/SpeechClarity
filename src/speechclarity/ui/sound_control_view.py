"""User-friendly main sound control screen (Stage 20)."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtWidgets as qw
from PySide6.QtCore import QEvent, Qt, Signal

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.live_stream import LiveAudioStream
from speechclarity.config import DEFAULT_HEADPHONES_MODEL, RESULTS_DIR, SAMPLE_RATE_HZ
from speechclarity.core.sound_profiles import apply_profile_controls
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.dsp.rnnoise import RnnoiseStatus, StreamingRnnoiseProcessor
from speechclarity.ui import texts
from speechclarity.ui.enhancer_summary import (
    describe_live_stream_status,
    load_active_enhancer_settings,
)
from speechclarity.ui.fine_tuning_section import FineTuningSection
from speechclarity.ui.hero_banner_widget import HeroPowerBannerWidget
from speechclarity.ui.sound_controls_panel import SoundControlsPanel
from speechclarity.ui.theme import CYAN, TEXT_MUTED


class SoundControlView(qw.QWidget):
    """Main control view: explicit power, hold-original A/B, call, strength, scenarios, presets."""

    open_wizard_requested = Signal()
    open_setup_wizard_requested = Signal()
    open_details_requested = Signal()
    call_toggle_requested = Signal()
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
        self._hold_bypass_active = False
        self._rnnoise_probe: StreamingRnnoiseProcessor | None = None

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
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = qw.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(qw.QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        page = qw.QWidget()
        page_lay = qw.QVBoxLayout(page)
        page_lay.setContentsMargins(24, 18, 24, 24)
        page_lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        scroll.setWidget(page)

        container = qw.QWidget()
        container.setMaximumWidth(760)
        root = qw.QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        top_row = qw.QHBoxLayout()
        self.wizard_button = qw.QPushButton("Пройти тест слуха")
        self.wizard_button.setProperty("variant", "accent_outline")
        self.wizard_button.setMinimumHeight(38)
        self.wizard_button.clicked.connect(self.open_wizard_requested.emit)
        top_row.addWidget(self.wizard_button)

        self.setup_wizard_button = qw.QPushButton("Мастер подключения")
        self.setup_wizard_button.setMinimumHeight(38)
        self.setup_wizard_button.clicked.connect(self.open_setup_wizard_requested.emit)
        top_row.addWidget(self.setup_wizard_button)
        top_row.addStretch(1)

        self.details_button = qw.QPushButton("⚙ Настройки")
        self.details_button.setMinimumHeight(38)
        self.details_button.clicked.connect(self.open_details_requested.emit)
        top_row.addWidget(self.details_button)
        root.addLayout(top_row)

        self.hero_banner = HeroPowerBannerWidget()
        self.stream_status_label = self.hero_banner.stream_status_label
        self.headphones_label = self.hero_banner.headphones_label
        self.hero_banner.power_button.clicked.connect(lambda _c: self.power_button.click())
        root.addWidget(self.hero_banner)

        self.controls_panel = SoundControlsPanel(self)
        cp = self.controls_panel
        self.power_button, self.hold_original_button = cp.power_button, cp.hold_original_button
        self.call_button, self.strength_slider = cp.call_button, cp.strength_slider
        self.strength_value_label = cp.strength_value_label
        self.scenario_buttons, self.preset_buttons = cp.scenario_buttons, cp.preset_buttons
        cp.power_toggled.connect(self._on_power_toggled)
        cp.hold_pressed.connect(lambda: self._set_hold_bypass(True))
        cp.hold_released.connect(lambda: self._set_hold_bypass(False))
        cp.call_clicked.connect(self.call_toggle_requested.emit)
        cp.strength_changed.connect(self._on_strength_changed)
        cp.scenario_selected.connect(self._on_scenario_selected)
        cp.preset_selected.connect(self._on_preset_selected)
        root.addWidget(cp)

        self.fine_tuning_section = FineTuningSection(self)
        ft = self.fine_tuning_section
        self.fine_tuning_toggle, self.fine_tuning_container = ft.toggle_button, ft.container
        self.sliders_container, self.eq_widget = ft.sliders_container, ft.eq_widget
        self.clarity_slider, self.clarity_value_label = ft.clarity_slider, ft.clarity_value_label
        self.dynamic_slider, self.dynamic_value_label = ft.dynamic_slider, ft.dynamic_value_label
        self.volume_slider, self.volume_value_label = ft.volume_slider, ft.volume_value_label
        self.rnnoise_checkbox = ft.rnnoise_checkbox
        self.rnnoise_status_label = ft.rnnoise_status_label
        self._sliders_opacity, self._eq_opacity = ft.sliders_opacity, ft.eq_opacity
        ft.params_changed.connect(self._on_params_changed)
        ft.eq_changed.connect(self._on_eq_changed)
        ft.rnnoise_toggled.connect(self._on_rnnoise_toggled)
        root.addWidget(ft)

        page_lay.addWidget(container)
        for child in self.findChildren(qw.QWidget):
            child.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        etype = event.type()
        if etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if event.key() == Qt.Key.Key_F8 and not event.isAutoRepeat():
                self._set_hold_bypass(etype == QEvent.Type.KeyPress)
                return True
        elif etype == QEvent.Type.Hide and self._hold_bypass_active:
            self._set_hold_bypass(False)
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_F8 and not event.isAutoRepeat():
            self._set_hold_bypass(True)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_F8 and not event.isAutoRepeat():
            self._set_hold_bypass(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        if self._hold_bypass_active:
            self._set_hold_bypass(False)
        super().hideEvent(event)

    @property
    def is_hold_bypass_active(self) -> bool:
        return self._hold_bypass_active

    def _set_hold_bypass(self, active: bool) -> None:
        flag = bool(active)
        if self._hold_bypass_active == flag:
            return
        self._hold_bypass_active = flag
        self.controls_panel.set_hold_active(flag)
        if self.live_stream is not None and self.live_stream.is_running:
            self.live_stream.set_bypass(True if flag else not self.settings.enabled)
        self._refresh_stream_status()

    def set_call_active(self, active: bool, hotkey_label: str = "") -> None:
        self.controls_panel.set_call_active(active, hotkey_label)

    def set_repository(self, repository: StimulusRepository | None) -> None:
        self.repository = repository

    def set_live_stream(self, live_stream: LiveAudioStream | None) -> None:
        self.live_stream = live_stream
        self._refresh_stream_status()

    def headphones_model(self) -> str:
        return self.settings.headphones_model.strip() or DEFAULT_HEADPHONES_MODEL

    def set_headphones_model(self, model: str) -> None:
        clean = model.strip() or DEFAULT_HEADPHONES_MODEL
        if clean == self.settings.headphones_model:
            return
        self._commit(self.settings.model_copy(update={"headphones_model": clean}))
        self._refresh_stream_status()

    def mark_onboarding_completed(self) -> None:
        if not self.settings.onboarding_completed:
            self._commit(self.settings.model_copy(update={"onboarding_completed": True}))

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
        updated = settings.model_copy(
            update={
                "onboarding_completed": True,
                "correction_strength_pct": 100,
                "scenario": "normal",
                "preset_id": None,
                "rnnoise_enabled": False,
            }
        )
        self.set_settings(updated, save=save, notify_stream=notify_stream)
        self.settings_changed.emit(self.settings)

    def reset_to_defaults(self) -> None:
        """Reset EQ and enhancement sliders to 0 while keeping power & headphones."""
        zeros = {band: 0.0 for band in self.settings.eq_left_db}
        updated = self.settings.model_copy(
            update={
                "eq_left_db": dict(zeros),
                "eq_right_db": dict(zeros),
                "clarity": 0.0,
                "dynamic_boost": 0.0,
                "volume_db": 0.0,
                "correction_strength_pct": 100,
                "scenario": "normal",
                "preset_id": None,
                "rnnoise_enabled": False,
            }
        )
        self._apply_settings_to_widgets(updated)
        self._commit(updated)

    def set_output_device(self, device_name: str | None, hostapi: str | None = None) -> None:
        clean_name = (
            device_name.strip() if isinstance(device_name, str) and device_name.strip() else None
        )
        clean_ha = hostapi.strip() if isinstance(hostapi, str) and hostapi.strip() else None
        if (
            clean_name == self.settings.output_device_name
            and clean_ha == self.settings.output_hostapi
        ):
            return
        updated = self.settings.model_copy(
            update={"output_device_name": clean_name, "output_hostapi": clean_ha}
        )
        self._commit(updated)
        if self.live_stream is not None:
            setter = getattr(self.live_stream, "set_output_device", None)
            if callable(setter):
                setter(clean_name, clean_ha)
            if self.live_stream.is_running:
                self.live_stream.set_bypass(
                    True if self._hold_bypass_active else not updated.enabled
                )
        self._refresh_stream_status()

    def ensure_live_stream_synced(self) -> None:
        """Keep live_stream running and toggle bypass to match settings.enabled."""
        self._sync_stream_bypass(self.settings.enabled)
        self._refresh_stream_status(
            override=self.load_warning if not self.settings.enabled else None
        )

    def _sync_stream_bypass(self, enabled: bool) -> None:
        if self.live_stream is None:
            return
        if not self.live_stream.is_running:
            self.live_stream.start()
        self.live_stream.set_bypass(True if self._hold_bypass_active else not enabled)

    def stop_all(self) -> None:
        self._hold_bypass_active = False
        self.controls_panel.set_hold_active(False)
        if self.live_stream is not None and self.live_stream.is_running:
            self.live_stream.stop()
        self._refresh_stream_status()

    def _apply_settings_to_widgets(self, s: SoundEnhancerSettings) -> None:
        self.controls_panel.apply_settings(s)
        self.fine_tuning_section.apply_settings(s)
        self._style_power_button(s.enabled)

    def _style_power_button(self, enabled: bool) -> None:
        self.hero_banner.set_enabled_state(enabled)
        self.controls_panel.set_power_state(enabled)
        self.fine_tuning_section.set_enabled_opacity(enabled)

    def _refresh_stream_status(self, *, override: str | None = None) -> None:
        text, color = describe_live_stream_status(
            self.live_stream,
            hold_bypass_active=self._hold_bypass_active,
            fallback_text=texts.VBCABLE_FALLBACK_TEXT,
            cyan_color=CYAN,
            muted_color=TEXT_MUTED,
            override=override,
        )
        self._stream_status_text, self._stream_status_color = text, color
        self.hero_banner.set_cable_status(text, color)
        active_out = (
            getattr(self.live_stream, "active_output_name", None)
            if self.live_stream is not None and self.live_stream.is_running
            else None
        )
        display_hp = (
            self.settings.output_device_name
            or (
                self.headphones_model()
                if self.headphones_model() != DEFAULT_HEADPHONES_MODEL
                else None
            )
            or active_out
            or self.headphones_model()
        )
        self.hero_banner.set_headphones_text(display_hp, self.settings.enabled)
        self.fine_tuning_section.set_rnnoise_status(self._query_rnnoise_status())

    def _query_rnnoise_status(self) -> RnnoiseStatus:
        fn = getattr(self.live_stream, "rnnoise_status", None)
        if callable(fn):
            return fn()
        if self._rnnoise_probe is None:
            self._rnnoise_probe = StreamingRnnoiseProcessor(sample_rate_hz=SAMPLE_RATE_HZ)
        return self._rnnoise_probe.status(enabled=bool(self.settings.rnnoise_enabled))

    def _commit(self, updated: SoundEnhancerSettings) -> None:
        self.settings = updated
        self.fine_tuning_section.refresh_labels(updated)
        updated.save_json(self.enhancer_path)
        if self.live_stream is not None:
            self.live_stream.update_settings(updated)
        self.settings_changed.emit(updated)

    def _on_power_toggled(self, enabled: bool) -> None:
        self._style_power_button(enabled)
        self._commit(self.settings.model_copy(update={"enabled": enabled}))
        self._sync_stream_bypass(enabled)
        self._refresh_stream_status()

    def _on_strength_changed(self, value: int) -> None:
        updated = apply_profile_controls(self.settings, strength_pct=value)
        self._apply_settings_to_widgets(updated)
        self._commit(updated)

    def _on_scenario_selected(self, scenario_id: str) -> None:
        updated = apply_profile_controls(self.settings, scenario=scenario_id)  # type: ignore[arg-type]
        self._apply_settings_to_widgets(updated)
        self._commit(updated)

    def _on_preset_selected(self, preset_id: str) -> None:
        updated = apply_profile_controls(self.settings, preset_id=preset_id, enable_on_preset=True)
        self._apply_settings_to_widgets(updated)
        self._commit(updated)
        self._sync_stream_bypass(updated.enabled)
        self._refresh_stream_status()

    def _on_params_changed(self, clarity: float, dynamic_boost: float, volume_db: float) -> None:
        self._commit(
            self.settings.model_copy(
                update={"clarity": clarity, "dynamic_boost": dynamic_boost, "volume_db": volume_db}
            )
        )

    def _on_eq_changed(self, left_db: dict[int, float], right_db: dict[int, float]) -> None:
        self._commit(
            self.settings.model_copy(
                update={"eq_left_db": dict(left_db), "eq_right_db": dict(right_db)}
            )
        )

    def _on_rnnoise_toggled(self, enabled: bool) -> None:
        status = self._query_rnnoise_status()
        target = bool(enabled) if status.available else False
        self._commit(self.settings.model_copy(update={"rnnoise_enabled": target}))
        self.fine_tuning_section.set_rnnoise_status(self._query_rnnoise_status())
