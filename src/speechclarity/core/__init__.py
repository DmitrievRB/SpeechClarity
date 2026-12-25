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
from speechclarity.core.din_session import DINConfig, DINPrompt, DINSession
from speechclarity.core.simulator import (
    BUILTIN_LISTENER_PROFILES,
    SimulationResult,
    VirtualListener,
    VirtualListenerProfile,
    run_simulated_session,
)
from speechclarity.core.staircase import AdaptiveStaircase, StaircaseConfig
from speechclarity.core.stimuli import StimulusRepository

__all__ = [
    "AdaptiveStaircase",
    "AXConfig",
    "AXPrompt",
    "AXSession",
    "BUILTIN_LISTENER_PROFILES",
    "ClarityABPrompt",
    "ClarityABResult",
    "ClarityABSession",
    "DINConfig",
    "DINPrompt",
    "DINSession",
    "DynamicBoostPrompt",
    "DynamicBoostResult",
    "DynamicBoostSession",
    "ReplayLimitExceededError",
    "SimulationResult",
    "StaircaseConfig",
    "StimulusRepository",
    "VirtualListener",
    "VirtualListenerProfile",
    "VolumeComfortPrompt",
    "VolumeComfortResult",
    "VolumeComfortSession",
    "build_hearing_profile",
    "compute_confidence_score",
    "compute_false_alarm_rate",
    "recommended_gain_for_threshold",
    "run_simulated_session",
]
