"""PySide6 + pyqtgraph GUI package for SpeechClarity."""

from speechclarity.ui.audiogram_widget import AudiogramWidget
from speechclarity.ui.auto_step_widgets import (
    ClarityAutoStepWidget,
    DynamicAutoStepWidget,
    VolumeAutoStepWidget,
)
from speechclarity.ui.calibration_view import CalibrationView
from speechclarity.ui.call_mode_controller import CallModeController
from speechclarity.ui.call_overlay import CallAutoLevelOverlay
from speechclarity.ui.details_view import DetailsView
from speechclarity.ui.eq_curve_widget import EqCurveWidget
from speechclarity.ui.eq_faders_widget import EqFadersWidget
from speechclarity.ui.hero_banner_widget import HeroPowerBannerWidget
from speechclarity.ui.hotkey import GlobalHotkeyManager
from speechclarity.ui.main import MainWindow, create_application, main
from speechclarity.ui.report_view import ReportView
from speechclarity.ui.signal_lamp_widget import SignalLampWidget
from speechclarity.ui.sound_control_view import SoundControlView
from speechclarity.ui.speech_tuning_step_widget import SpeechTuningStepWidget
from speechclarity.ui.test_view import TestView
from speechclarity.ui.theme import apply_cyan_theme
from speechclarity.ui.wizard_done_widget import WizardDoneWidget
from speechclarity.ui.wizard_view import TuningWizardView

__all__ = [
    "AudiogramWidget",
    "CalibrationView",
    "CallAutoLevelOverlay",
    "CallModeController",
    "ClarityAutoStepWidget",
    "DetailsView",
    "DynamicAutoStepWidget",
    "EqCurveWidget",
    "EqFadersWidget",
    "GlobalHotkeyManager",
    "HeroPowerBannerWidget",
    "MainWindow",
    "ReportView",
    "SignalLampWidget",
    "SoundControlView",
    "SpeechTuningStepWidget",
    "TestView",
    "TuningWizardView",
    "VolumeAutoStepWidget",
    "WizardDoneWidget",
    "apply_cyan_theme",
    "create_application",
    "main",
]
