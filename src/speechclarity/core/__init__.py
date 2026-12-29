"""Core testing logic without UI (staircases, DIN/AX sessions, analyzer, simulator)."""

from speechclarity.core.analyzer import (
    build_hearing_profile,
    compute_confidence_score,
    compute_false_alarm_rate,
    recommended_gain_for_threshold,
)
from speechclarity.core.auto_tuning import (
    ClarityABPrompt,
    ClarityABResult,
    ClarityABSession,
    DynamicBoostPrompt,
    DynamicBoostResult,
    DynamicBoostSession,
    VolumeComfortPrompt,
    VolumeComfortResult,
    VolumeComfortSession,
)
from speechclarity.core.ax_session import AXConfig, AXPrompt, AXSession, ReplayLimitExceededError
from speechclarity.core.call_auto_level import (
    CallAutoLevelSession,
    CallPhase,
    CallSummary,
    LimitReason,
    TrimUpdate,
)
from speechclarity.core.call_logger import CALL_LOGS_SUBDIR, CallDiagnosticLogger
from speechclarity.core.call_reference import (
    DEFAULT_FALLBACK_REF_PRE_DB,
    compute_enhancer_fingerprint,
    compute_reference_level_db,
)
from speechclarity.core.din_session import DINConfig, DINPrompt, DINSession
from speechclarity.core.simulator import (
    BUILTIN_LISTENER_PROFILES,
    SimulationResult,
    VirtualListener,
    VirtualListenerProfile,
    run_simulated_session,
)
from speechclarity.core.speech_level_meter import MeterSnapshot, SpeechLevelMeter
from speechclarity.core.staircase import AdaptiveStaircase, StaircaseConfig
from speechclarity.core.stimuli import StimulusRepository

__all__ = [
    "AdaptiveStaircase",
    "AXConfig",
    "AXPrompt",
    "AXSession",
    "BUILTIN_LISTENER_PROFILES",
    "CALL_LOGS_SUBDIR",
    "CallAutoLevelSession",
    "CallDiagnosticLogger",
    "CallPhase",
    "CallSummary",
    "ClarityABPrompt",
    "ClarityABResult",
    "ClarityABSession",
    "DEFAULT_FALLBACK_REF_PRE_DB",
    "DINConfig",
    "DINPrompt",
    "DINSession",
    "DynamicBoostPrompt",
    "DynamicBoostResult",
    "DynamicBoostSession",
    "LimitReason",
    "MeterSnapshot",
    "ReplayLimitExceededError",
    "SimulationResult",
    "SpeechLevelMeter",
    "StaircaseConfig",
    "StimulusRepository",
    "TrimUpdate",
    "VirtualListener",
    "VirtualListenerProfile",
    "VolumeComfortPrompt",
    "VolumeComfortResult",
    "VolumeComfortSession",
    "build_hearing_profile",
    "compute_enhancer_fingerprint",
    "compute_reference_level_db",
    "compute_confidence_score",
    "compute_false_alarm_rate",
    "recommended_gain_for_threshold",
    "run_simulated_session",
]
