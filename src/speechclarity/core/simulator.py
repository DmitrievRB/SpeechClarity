"""Virtual listener psychometric simulator for headless end-to-end verification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.core.analyzer import build_hearing_profile
from speechclarity.core.ax_session import AXConfig, AXPrompt, AXSession
from speechclarity.core.din_session import DINConfig, DINPrompt, DINSession
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import (
    AXAnswer,
    AXTrial,
    DINTrial,
    HearingProfile,
    SessionSettings,
)


@dataclass(frozen=True, slots=True)
class VirtualListenerProfile:
    """Psychometric ground-truth profile for a simulated listener."""

    name: str
    description: str
    din_srt_db: float
    left_thresholds_db: dict[int, float]
    right_thresholds_db: dict[int, float]
    false_alarm_rate: float = 0.05
    lapse_rate: float = 0.03
    din_slope_db: float = 1.5
    ax_slope_db: float = 1.2

    def target_threshold(self, ear: Literal["left", "right", "binaural"], band_hz: int) -> float:
        if ear == "left":
            return self.left_thresholds_db.get(band_hz, 0.0)
        if ear == "right":
            return self.right_thresholds_db.get(band_hz, 0.0)
        # Binaural performance is governed by the better ear.
        return min(
            self.left_thresholds_db.get(band_hz, 0.0),
            self.right_thresholds_db.get(band_hz, 0.0),
        )


BUILTIN_LISTENER_PROFILES: dict[str, VirtualListenerProfile] = {
    "normal_hearing": VirtualListenerProfile(
        name="normal_hearing",
        description="Нормальный слух без потери на всех частотах",
        din_srt_db=-6.0,
        false_alarm_rate=0.05,
        lapse_rate=0.02,
        left_thresholds_db={500: 0.5, 1000: 0.5, 2000: 0.5, 3000: 0.8, 4000: 1.0, 6000: 1.2},
        right_thresholds_db={500: 0.6, 1000: 0.5, 2000: 0.6, 3000: 0.8, 4000: 0.9, 6000: 1.1},
    ),
    "dip_4khz_left": VirtualListenerProfile(
        name="dip_4khz_left",
        description="Выраженный провал на 4 кГц (и умеренно на 6 кГц) в левом ухе",
        din_srt_db=-3.0,
        false_alarm_rate=0.06,
        lapse_rate=0.03,
        left_thresholds_db={500: 0.5, 1000: 0.5, 2000: 0.8, 3000: 1.2, 4000: 18.0, 6000: 11.0},
        right_thresholds_db={500: 0.5, 1000: 0.5, 2000: 0.6, 3000: 0.8, 4000: 1.0, 6000: 1.0},
    ),
    "high_freq_sloping": VirtualListenerProfile(
        name="high_freq_sloping",
        description="Высокочастотное снижение слуха (пресбиакузия)",
        din_srt_db=-1.5,
        false_alarm_rate=0.08,
        lapse_rate=0.04,
        left_thresholds_db={500: 0.5, 1000: 0.6, 2000: 1.2, 3000: 4.5, 4000: 10.0, 6000: 16.0},
        right_thresholds_db={500: 0.6, 1000: 0.7, 2000: 1.5, 3000: 5.0, 4000: 10.5, 6000: 16.5},
    ),
    "asymmetric_3k_4k": VirtualListenerProfile(
        name="asymmetric_3k_4k",
        description="Асимметрия порогов на 3 и 4 кГц между левым и правым ухом",
        din_srt_db=-3.5,
        false_alarm_rate=0.07,
        lapse_rate=0.03,
        left_thresholds_db={500: 0.8, 1000: 0.8, 2000: 0.8, 3000: 10.0, 4000: 14.0, 6000: 8.0},
        right_thresholds_db={500: 0.8, 1000: 0.7, 2000: 0.7, 3000: 1.5, 4000: 2.5, 6000: 3.0},
    ),
    "unreliable_guesser": VirtualListenerProfile(
        name="unreliable_guesser",
        description="Испытуемый с высокой частотой ложных тревог на контрольных парах",
        din_srt_db=-4.0,
        false_alarm_rate=0.38,
        lapse_rate=0.08,
        left_thresholds_db={500: 1.0, 1000: 1.0, 2000: 1.0, 3000: 1.5, 4000: 2.0, 6000: 2.0},
        right_thresholds_db={500: 1.0, 1000: 1.0, 2000: 1.0, 3000: 1.5, 4000: 2.0, 6000: 2.0},
    ),
}


class VirtualListener:
    """Simulates human DIN and AX responses using logistic psychometric curves."""

    def __init__(self, profile: VirtualListenerProfile, *, seed: int = 123) -> None:
        self.profile = profile
        self.rng = np.random.default_rng(seed)

    def respond_din(self, prompt: DINPrompt) -> str:
        z = (prompt.snr_db - self.profile.din_srt_db) / self.profile.din_slope_db
        p_correct = (1.0 - self.profile.lapse_rate) / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        if float(self.rng.random()) < p_correct:
            return prompt.target_digits
        wrong = int(prompt.target_digits[0])
        alt_first = (wrong + 1) % 10
        return f"{alt_first}{prompt.target_digits[1:]}"

    def respond_ax(self, prompt: AXPrompt) -> AXAnswer:
        if prompt.is_same_pair:
            is_fa = float(self.rng.random()) < self.profile.false_alarm_rate
            return "different" if is_fa else "same"

        theta = self.profile.target_threshold(prompt.ear, prompt.band_hz)
        # Shift logit by +0.881 so P(detect | gain == theta) == 0.707 (2-down 1-up target).
        z = ((prompt.gain_db - theta) / self.profile.ax_slope_db) + 0.881
        p_detect = (1.0 - self.profile.lapse_rate) / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        if float(self.rng.random()) < p_detect:
            return "different"
        if float(self.rng.random()) < self.profile.false_alarm_rate:
            return "different"
        return "same"


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Complete artifacts from a simulated DIN + AX diagnostic run."""

    profile: HearingProfile
    din_trials: list[DINTrial]
    ax_trials: list[AXTrial]
    din_srt_db: float | None
    ax_staircase_trials: dict[tuple[str, int, str], int]
    converged_fraction: float
    audio_backend: FakeAudioBackend


def run_simulated_session(
    repository: StimulusRepository,
    listener_profile: VirtualListenerProfile,
    settings: SessionSettings | None = None,
    *,
    din_config: DINConfig | None = None,
    ax_config: AXConfig | None = None,
    seed: int = 42,
) -> SimulationResult:
    """Execute a complete headless DIN + AX session against a VirtualListener."""
    resolved_settings = settings or SessionSettings()
    backend = FakeAudioBackend(sample_rate_hz=repository.sample_rate_hz)
    listener = VirtualListener(listener_profile, seed=seed + 1000)

    din = DINSession(
        repository,
        resolved_settings,
        config=din_config,
        audio_backend=backend,
        seed=seed,
    )
    while not din.is_finished:
        prompt = din.play_current()
        din.submit_response(listener.respond_din(prompt))

    ax = AXSession(
        repository,
        resolved_settings,
        config=ax_config,
        audio_backend=backend,
        seed=seed + 1,
    )
    while not ax.is_finished:
        prompt = ax.play_current()
        ax.submit_answer(listener.respond_ax(prompt))

    din_srt = din.overall_srt()
    conv_fraction = ax.converged_fraction()
    hearing_profile = build_hearing_profile(
        resolved_settings,
        din.trials,
        ax.trials,
        staircase_thresholds=ax.thresholds(),
        din_srt_db=din_srt,
        converged_fraction=conv_fraction,
    )
    step_counts = {
        (str(k[0]), k[1], str(k[2])): sc.trials_completed for k, sc in ax.staircases.items()
    }
    return SimulationResult(
        profile=hearing_profile,
        din_trials=din.trials,
        ax_trials=ax.trials,
        din_srt_db=din_srt,
        ax_staircase_trials=step_counts,
        converged_fraction=conv_fraction,
        audio_backend=backend,
    )
