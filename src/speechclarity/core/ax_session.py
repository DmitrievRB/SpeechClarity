"""Frequency-targeted AX (same-different) testing session without UI."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import CATCH_TRIAL_RATIO, MAX_REPLAYS_PER_TRIAL, SAMPLE_RATE_HZ
from speechclarity.core.staircase import AdaptiveStaircase, StaircaseConfig
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import AXAnswer, AXTrial, EarChannel, SessionSettings, VoiceGender
from speechclarity.dsp.mixer import build_ax_stimulus_pair

StaircaseVoice = Literal["male", "female", "combined"]
StaircaseKey = tuple[EarChannel, int, StaircaseVoice]


class ReplayLimitExceededError(RuntimeError):
    """Raised when a user tries to replay an AX trial beyond max_replays."""


@dataclass(frozen=True, slots=True)
class AXConfig:
    """Configuration for the frequency-targeted AX discrimination test."""

    start_gain_db: float = 0.0
    min_gain_db: float = 0.0
    max_gain_db: float = 24.0
    step_sizes: tuple[float, ...] = (4.0, 2.0, 1.0)
    max_different_trials_per_staircase: int = 18
    max_reversals: int = 4
    min_level_streak_to_stop: int | None = 4
    max_level_streak_to_stop: int | None = 3
    catch_trial_ratio: float = min(0.30, max(0.27, CATCH_TRIAL_RATIO))
    max_replays: int = MAX_REPLAYS_PER_TRIAL
    use_pink_noise: bool | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.catch_trial_ratio <= 0.5):
            raise ValueError(
                f"catch_trial_ratio must be in [0.0, 0.5], got {self.catch_trial_ratio}"
            )
        if self.max_replays < 0:
            raise ValueError(f"max_replays must be >= 0, got {self.max_replays}")


@dataclass(frozen=True, slots=True)
class AXPrompt:
    """Single AX stimulus pair presented to the listener."""

    trial_index: int
    ear: EarChannel
    band_hz: int
    voice_gender: VoiceGender
    staircase_key: StaircaseKey
    stimulus_a_id: str
    stimulus_b_id: str
    is_same_pair: bool
    gain_db: float
    replays_used: int
    max_replays: int
    audio: np.ndarray

    @property
    def can_replay(self) -> bool:
        return self.replays_used < self.max_replays


class AXSession:
    """Manages 6- or 12-staircase-per-ear AX testing with 25-30% catch trials."""

    def __init__(
        self,
        repository: StimulusRepository,
        settings: SessionSettings,
        *,
        config: AXConfig | None = None,
        audio_backend: AudioBackend | None = None,
        seed: int = 42,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self.config = config or AXConfig()
        self.audio_backend = audio_backend
        self.rng = np.random.default_rng(seed)

        ear_mode = settings.ear_mode
        sep_voices = settings.separate_voice_staircases
        self.ears: list[EarChannel] = ["left", "right"] if ear_mode == "separate" else ["binaural"]
        voices: list[StaircaseVoice] = ["male", "female"] if sep_voices else ["combined"]
        sc_cfg = StaircaseConfig(
            start_level=self.config.start_gain_db, min_level=self.config.min_gain_db,
            max_level=self.config.max_gain_db, step_sizes=self.config.step_sizes,
            n_down=2, n_up=1, max_trials=self.config.max_different_trials_per_staircase,
            max_reversals=self.config.max_reversals,
            min_level_streak_to_stop=self.config.min_level_streak_to_stop,
            max_level_streak_to_stop=self.config.max_level_streak_to_stop,
        )
        self._staircases: dict[StaircaseKey, AdaptiveStaircase] = {
            (ear, band_hz, voice): AdaptiveStaircase(sc_cfg)
            for ear in self.ears
            for band_hz in settings.bands_hz
            for voice in voices
        }
        self._voice_toggle: dict[StaircaseKey, int] = {key: 0 for key in self._staircases}
        self._schedule_cursor = 0
        self._catch_bag: list[bool] = []
        self.trials: list[AXTrial] = []
        self._current_prompt: AXPrompt | None = None

    @property
    def staircases(self) -> dict[StaircaseKey, AdaptiveStaircase]:
        return self._staircases

    @property
    def is_finished(self) -> bool:
        all_done = all(sc.is_finished for sc in self._staircases.values())
        return all_done and self._current_prompt is None

    @property
    def current_prompt(self) -> AXPrompt | None:
        return self._current_prompt

    def next_trial(self) -> AXPrompt:
        """Prepare the next AX pair (or return the active prompt if unanswered)."""
        if self._current_prompt is not None:
            return self._current_prompt
        if self.is_finished:
            raise RuntimeError("AX session is already finished")

        key = self._select_next_staircase()
        ear, band_hz, sc_voice = key
        voice = self._resolve_voice(key, sc_voice)
        is_same_pair = self._draw_is_same_pair()
        gain_db = self._staircases[key].current_level

        stim_a, stim_b = self.repository.pick_ax_pair(
            band_hz, voice, is_same_pair=is_same_pair, rng=self.rng
        )
        audio = self._render_pair(stim_a.id, stim_b.id, band_hz=band_hz, gain_db=gain_db, ear=ear)
        self._current_prompt = AXPrompt(
            trial_index=len(self.trials), ear=ear, band_hz=band_hz, voice_gender=voice,
            staircase_key=key, stimulus_a_id=stim_a.id, stimulus_b_id=stim_b.id,
            is_same_pair=is_same_pair, gain_db=gain_db, replays_used=0,
            max_replays=self.config.max_replays, audio=audio,
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = True) -> AXPrompt:
        """Prepare if needed and play the active AX prompt via AudioBackend."""
        return self._play_prompt(self.next_trial(), blocking=blocking)

    def replay_current(self, *, blocking: bool = True) -> AXPrompt:
        """Replay the current AX stimulus pair at most max_replays times."""
        if self._current_prompt is None:
            raise RuntimeError("No active AX trial to replay")
        prompt = self._current_prompt
        if not prompt.can_replay:
            raise ReplayLimitExceededError(
                f"Replay limit ({prompt.max_replays}) reached for trial {prompt.trial_index}"
            )
        updated = replace(prompt, replays_used=prompt.replays_used + 1)
        self._current_prompt = updated
        return self._play_prompt(updated, blocking=blocking)

    def _play_prompt(self, prompt: AXPrompt, *, blocking: bool) -> AXPrompt:
        if self.audio_backend is not None:
            sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
            self.audio_backend.play(prompt.audio, sample_rate_hz=sr, blocking=blocking)
        return prompt

    def submit_answer(self, user_answer: AXAnswer) -> AXTrial:
        """Record user answer; only non-catch trials update the staircase."""
        if self._current_prompt is None:
            raise RuntimeError("No active AX trial; call next_trial() first")

        prompt = self._current_prompt
        self._current_prompt = None
        if user_answer == "unheard":
            is_correct = False
        else:
            is_correct = user_answer == ("same" if prompt.is_same_pair else "different")

        trial = AXTrial(
            trial_index=prompt.trial_index, ear=prompt.ear, band_hz=prompt.band_hz,
            voice_gender=prompt.voice_gender, stimulus_a_id=prompt.stimulus_a_id,
            stimulus_b_id=prompt.stimulus_b_id, is_same_pair=prompt.is_same_pair,
            user_answer=user_answer, is_correct=is_correct,
            gain_db=prompt.gain_db, replays_used=prompt.replays_used,
        )
        self.trials.append(trial)
        if not prompt.is_same_pair:
            self._staircases[prompt.staircase_key].record_response(is_correct)
        return trial

    def thresholds(self) -> dict[StaircaseKey, float]:
        return {key: sc.estimated_threshold() for key, sc in self._staircases.items()}

    def completed_staircases_count(self) -> int:
        return sum(1 for sc in self._staircases.values() if sc.is_finished)

    def progress_fraction(self) -> float:
        if not self._staircases:
            return 0.0
        total = 0.0
        for sc in self._staircases.values():
            if sc.is_finished:
                total += 1.0
            else:
                total += min(0.95, sc.trials_completed / max(1, sc.config.max_trials))
        return max(0.0, min(1.0, total / len(self._staircases)))

    def converged_fraction(self) -> float:
        if not self._staircases:
            return 0.0
        converged = sum(
            1
            for sc in self._staircases.values()
            if len(sc.reversals) >= 2 or sc.is_finished
        )
        return converged / len(self._staircases)

    def _select_next_staircase(self) -> StaircaseKey:
        keys = list(self._staircases.keys())
        for _ in range(len(keys)):
            key = keys[self._schedule_cursor % len(keys)]
            self._schedule_cursor += 1
            if not self._staircases[key].is_finished:
                return key
        raise RuntimeError("No unfinished AX staircases remain")

    def _resolve_voice(self, key: StaircaseKey, sc_voice: StaircaseVoice) -> VoiceGender:
        if sc_voice in ("male", "female"):
            return sc_voice
        count = self._voice_toggle[key]
        self._voice_toggle[key] = count + 1
        return "female" if count % 2 == 0 else "male"

    def _draw_is_same_pair(self) -> bool:
        if self.config.catch_trial_ratio <= 0.0:
            return False
        if not self._catch_bag:
            bag_size = 11 if abs(self.config.catch_trial_ratio - 0.25) > 1e-6 else 12
            catch_count = max(1, int(round(bag_size * self.config.catch_trial_ratio)))
            bag = [True] * catch_count + [False] * (bag_size - catch_count)
            self._catch_bag = [bool(bag[i]) for i in self.rng.permutation(len(bag))]
        return self._catch_bag.pop()

    def _render_pair(
        self, stim_a_id: str, stim_b_id: str, *, band_hz: int, gain_db: float, ear: EarChannel
    ) -> np.ndarray:
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        use_noise = (
            self.settings.telephone_filter_300_3400hz
            if self.config.use_pink_noise is None
            else self.config.use_pink_noise
        )
        return build_ax_stimulus_pair(
            self.repository.load_audio(stim_a_id), self.repository.load_audio(stim_b_id),
            sample_rate_hz=sr, telephone_filter=self.settings.telephone_filter_300_3400hz,
            eq_gains_db={band_hz: gain_db} if abs(gain_db) >= 1e-6 else None,
            snr_db=self.settings.pink_noise_snr_db if use_noise else None,
            ear=ear, rng=self.rng,
        )
