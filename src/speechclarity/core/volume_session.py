"""Adaptive system-volume speech threshold session (pre-frequency stage)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from speechclarity.audio.backend import AudioBackend
from speechclarity.audio.volume import VolumeController
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.core.staircase import AdaptiveStaircase, StaircaseConfig
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import EarChannel, EarMode, VoiceGender, VolumeTrial
from speechclarity.dsp.filters import apply_fade
from speechclarity.dsp.mixer import process_speech


@dataclass(frozen=True, slots=True)
class VolumeConfig:
    """Configuration for the pre-frequency system volume threshold test."""

    start_volume_percent: float = 15.0
    min_volume_percent: float = 4.0
    max_volume_percent: float = 95.0
    initial_step_percent: float = 10.0
    medium_step_percent: float = 5.0
    fine_step_percent: float = 2.0
    max_trials: int = 10
    min_reversals: int = 2
    min_level_streak_to_stop: int = 2
    suprathreshold_margin_percent: float = 20.0
    min_working_volume_percent: float = 20.0
    max_working_volume_percent: float = 90.0


@dataclass(frozen=True, slots=True)
class VolumePrompt:
    """Single clean word/syllable stimulus played at a controlled system volume."""

    trial_index: int
    ear: EarChannel
    target_text: str
    choices: tuple[str, ...]
    voice_gender: VoiceGender
    volume_percent: float
    volume_db: float | None
    audio: np.ndarray
    sample_rate_hz: int


class VolumeThresholdSession:
    """Finds the minimum system volume % at which the user distinguishes speech."""

    def __init__(
        self,
        repository: StimulusRepository,
        *,
        volume_controller: VolumeController | None = None,
        audio_backend: AudioBackend | None = None,
        config: VolumeConfig | None = None,
        ear_mode: EarMode = "separate",
        seed: int = 42,
    ) -> None:
        self.repository = repository
        self.volume_controller = volume_controller
        self.audio_backend = audio_backend
        self.config = config or VolumeConfig()
        self.ear_mode: EarMode = ear_mode
        self.rng = np.random.default_rng(seed)
        self._staircase = AdaptiveStaircase(
            StaircaseConfig(
                start_level=self.config.start_volume_percent,
                min_level=self.config.min_volume_percent,
                max_level=self.config.max_volume_percent,
                step_sizes=(
                    self.config.initial_step_percent,
                    self.config.medium_step_percent,
                    self.config.fine_step_percent,
                ),
                n_down=1,
                n_up=1,
                max_trials=self.config.max_trials,
                max_reversals=self.config.min_reversals,
                min_level_streak_to_stop=self.config.min_level_streak_to_stop,
            )
        )
        self.trials: list[VolumeTrial] = []
        self._current_prompt: VolumePrompt | None = None
        self._voice_cursor = 0
        self._ear_cursor = 0

    @property
    def is_finished(self) -> bool:
        return self._staircase.is_finished and self._current_prompt is None

    @property
    def current_prompt(self) -> VolumePrompt | None:
        return self._current_prompt

    def _apply_volume(self, percent: float) -> tuple[float, float | None]:
        clamped = round(max(0.0, min(100.0, float(percent))), 1)
        if self.volume_controller is not None and self.volume_controller.is_available():
            state = self.volume_controller.set_volume_percent(clamped)
            return state.percent, state.level_db
        return clamped, None

    def _build_word_audio(
        self, voice: VoiceGender, ear: EarChannel
    ) -> tuple[str, tuple[str, ...], np.ndarray]:
        target, choice_stims = self.repository.pick_volume_choice_set(voice, rng=self.rng)
        sr = self.repository.sample_rate_hz
        seg = apply_fade(self.repository.load_audio(target.id), sample_rate_hz=sr)
        stereo = process_speech(
            seg,
            sample_rate_hz=sr,
            ear=ear,
            snr_db=None,
            eq_gains_db=None,
            telephone_filter=False,
            rng=self.rng,
        )
        choices = tuple(stim.text for stim in choice_stims)
        return target.text, choices, stereo

    def next_trial(self) -> VolumePrompt:
        """Prepare the next clean word stimulus and set system volume before playback."""
        if self._current_prompt is not None:
            return self._current_prompt
        if self._staircase.is_finished:
            raise RuntimeError("Volume threshold session is already finished")

        vol_percent, vol_db = self._apply_volume(self._staircase.current_level)
        voice: VoiceGender = "female" if self._voice_cursor % 2 == 0 else "male"
        self._voice_cursor += 1
        if self.ear_mode == "separate":
            ear: EarChannel = "left" if self._ear_cursor % 2 == 0 else "right"
            self._ear_cursor += 1
        else:
            ear = "binaural"
        target_text, choices, audio = self._build_word_audio(voice, ear)
        sr = self.repository.sample_rate_hz if self.repository is not None else SAMPLE_RATE_HZ

        self._current_prompt = VolumePrompt(
            trial_index=len(self.trials),
            ear=ear,
            target_text=target_text,
            choices=choices,
            voice_gender=voice,
            volume_percent=vol_percent,
            volume_db=vol_db,
            audio=audio,
            sample_rate_hz=sr,
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = True) -> VolumePrompt:
        """Ensure system volume matches the prompt and play it via audio_backend."""
        prompt = self.next_trial()
        self._apply_volume(prompt.volume_percent)
        if self.audio_backend is not None:
            self.audio_backend.play(
                prompt.audio, sample_rate_hz=prompt.sample_rate_hz, blocking=blocking
            )
        return prompt

    def submit_response(self, user_response: str) -> VolumeTrial:
        """Score one response (empty = 'can't hear') and step the volume staircase."""
        if self._current_prompt is None:
            raise RuntimeError("No active volume trial to submit")

        prompt = self._current_prompt
        normalized = user_response.strip().lower()
        is_correct = bool(normalized) and normalized == prompt.target_text.strip().lower()

        record = VolumeTrial(
            trial_index=prompt.trial_index,
            ear=prompt.ear,
            target_text=prompt.target_text,
            choices=list(prompt.choices),
            user_response=normalized,
            volume_percent=prompt.volume_percent,
            volume_db=prompt.volume_db,
            is_correct=is_correct,
        )
        self.trials.append(record)
        self._current_prompt = None
        self._staircase.record_response(is_correct)
        return record

    def threshold_volume_percent(self) -> float:
        """Estimated minimum system volume % at which speech becomes intelligible."""
        return round(self._staircase.estimated_threshold(), 1)

    def recommended_test_volume_percent(self) -> float:
        """Safe working system volume % above speech threshold for DIN/AX testing."""
        threshold = self.threshold_volume_percent()
        target = threshold + self.config.suprathreshold_margin_percent
        clamped = min(
            self.config.max_working_volume_percent,
            max(self.config.min_working_volume_percent, target),
        )
        return round(clamped, 1)
