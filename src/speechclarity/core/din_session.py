"""Digit-in-Noise (DIN) screening session logic without UI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.core.staircase import AdaptiveStaircase, StaircaseConfig
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import DINTrial, EarChannel, SessionSettings, VoiceGender
from speechclarity.dsp.filters import apply_fade
from speechclarity.dsp.mixer import process_speech


@dataclass(frozen=True, slots=True)
class DINConfig:
    """Configuration for the Digit-in-Noise (DIN) triplet protocol."""

    num_trials: int = 20
    start_snr_db: float = 4.0
    min_snr_db: float = -24.0
    max_snr_db: float = 20.0
    step_sizes: tuple[float, ...] = (4.0, 2.0, 1.0)
    max_reversals: int = 8
    digit_gap_sec: float = 0.22
    triplet_length: int = 3
    practice_trials: int = 0


@dataclass(frozen=True, slots=True)
class DINPrompt:
    """Single DIN triplet stimulus ready for playback and response."""

    trial_index: int
    ear: EarChannel
    voice_gender: VoiceGender
    target_digits: str
    stimulus_ids: tuple[str, ...]
    snr_db: float
    audio: np.ndarray
    is_practice: bool = False


class DINSession:
    """Manages DIN triplet generation, adaptive SNR staircase, and SRT calculation."""

    def __init__(
        self,
        repository: StimulusRepository,
        settings: SessionSettings,
        *,
        config: DINConfig | None = None,
        audio_backend: AudioBackend | None = None,
        seed: int = 42,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self.config = config or DINConfig()
        self.audio_backend = audio_backend
        self.rng = np.random.default_rng(seed)
        self.ears: list[EarChannel] = (
            ["left", "right"] if settings.ear_mode == "separate" else ["binaural"]
        )
        self._staircases: dict[EarChannel, AdaptiveStaircase] = {
            ear: AdaptiveStaircase(
                StaircaseConfig(
                    start_level=self.config.start_snr_db,
                    min_level=self.config.min_snr_db,
                    max_level=self.config.max_snr_db,
                    step_sizes=self.config.step_sizes,
                    n_down=1,
                    n_up=1,
                    max_trials=self.config.num_trials,
                    max_reversals=self.config.max_reversals,
                    min_level_streak_to_stop=None,
                )
            )
            for ear in self.ears
        }
        self._ear_cursor = 0
        self._practice_remaining = self.config.practice_trials
        self.trials: list[DINTrial] = []
        self._current_prompt: DINPrompt | None = None

    @property
    def is_finished(self) -> bool:
        all_done = all(sc.is_finished for sc in self._staircases.values())
        return all_done and self._current_prompt is None

    @property
    def current_prompt(self) -> DINPrompt | None:
        return self._current_prompt

    def next_trial(self) -> DINPrompt:
        """Prepare the next DIN triplet prompt (and do not advance until submitted)."""
        if self._current_prompt is not None:
            return self._current_prompt
        if self.is_finished:
            raise RuntimeError("DIN session is already finished")

        if self._practice_remaining > 0:
            ear = self.ears[0]
            snr_db = self.config.start_snr_db
            is_practice = True
            trial_idx = -self._practice_remaining
        else:
            ear = self._select_next_ear()
            snr_db = self._staircases[ear].current_level
            is_practice = False
            trial_idx = len(self.trials)

        voice: VoiceGender = "female" if self.rng.random() < 0.5 else "male"
        digits_map = self.repository.get_digit_stimuli(voice)
        keys = sorted(digits_map.keys())
        chosen_digits = self.rng.choice(keys, size=self.config.triplet_length, replace=False)
        target_digits = "".join(str(d) for d in chosen_digits)
        stim_ids = tuple(digits_map[str(d)].id for d in chosen_digits)

        audio = self._render_triplet(stim_ids, snr_db=snr_db, ear=ear)
        self._current_prompt = DINPrompt(
            trial_index=trial_idx,
            ear=ear,
            voice_gender=voice,
            target_digits=target_digits,
            stimulus_ids=stim_ids,
            snr_db=snr_db,
            audio=audio,
            is_practice=is_practice,
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = True) -> DINPrompt:
        """Prepare if needed and play the current DIN prompt via AudioBackend."""
        prompt = self.next_trial()
        if self.audio_backend is not None:
            self.audio_backend.play(
                prompt.audio,
                sample_rate_hz=self.repository.sample_rate_hz,
                blocking=blocking,
            )
        return prompt

    def submit_response(self, user_response: str) -> DINTrial | None:
        """Score user digit entry, update staircase, and return DINTrial (None for practice)."""
        if self._current_prompt is None:
            raise RuntimeError("No active DIN trial; call next_trial() first")

        prompt = self._current_prompt
        self._current_prompt = None
        cleaned = "".join(ch for ch in user_response if ch.isdigit())

        if prompt.is_practice:
            self._practice_remaining -= 1
            return None

        is_correct = cleaned == prompt.target_digits
        trial = DINTrial(
            trial_index=prompt.trial_index,
            ear=prompt.ear,
            target_digits=prompt.target_digits,
            user_response=cleaned,
            snr_db=prompt.snr_db,
            is_correct=is_correct,
        )
        self.trials.append(trial)
        self._staircases[prompt.ear].record_response(is_correct)
        return trial

    def ear_srt(self, ear: EarChannel) -> float:
        return self._staircases[ear].estimated_threshold()

    def overall_srt(self) -> float | None:
        if not self.trials:
            return None
        active_ears = [ear for ear in self.ears if self._staircases[ear].trials_completed > 0]
        if not active_ears:
            return None
        values = [self._staircases[ear].estimated_threshold() for ear in active_ears]
        return round(sum(values) / len(values), 2)

    def _select_next_ear(self) -> EarChannel:
        for _ in range(len(self.ears)):
            ear = self.ears[self._ear_cursor % len(self.ears)]
            self._ear_cursor += 1
            if not self._staircases[ear].is_finished:
                return ear
        raise RuntimeError("No unfinished DIN staircases remain")

    def _render_triplet(
        self,
        stimulus_ids: tuple[str, ...],
        *,
        snr_db: float,
        ear: EarChannel,
    ) -> np.ndarray:
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        gap = np.zeros(max(0, int(round(self.config.digit_gap_sec * sr))), dtype=np.float64)
        chunks: list[np.ndarray] = []
        for idx, stim_id in enumerate(stimulus_ids):
            if idx > 0 and gap.size > 0:
                chunks.append(gap)
            token = apply_fade(self.repository.load_audio(stim_id), sample_rate_hz=sr)
            chunks.append(token)
        concatenated = np.concatenate(chunks)
        return process_speech(
            concatenated,
            sample_rate_hz=sr,
            telephone_filter=self.settings.telephone_filter_300_3400hz,
            snr_db=snr_db,
            ear=ear,
            rng=self.rng,
        )
