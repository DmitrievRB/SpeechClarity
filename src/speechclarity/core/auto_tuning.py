"""Pure-Python automatic tuning engines for Steps 3, 4, and 5 (no UI, no Qt)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import FADE_MS, SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings, Stimulus
from speechclarity.dsp.enhancer import apply_enhancer
from speechclarity.dsp.filters import bandpass_filter, soft_limit
from speechclarity.dsp.mixer import process_speech
from speechclarity.dsp.noise import compute_rms

ABSide = Literal["A", "B"]
ClarityChoice = Literal["A", "B", "same"]
DynamicChoice = Literal["too_quiet", "comfortable", "too_harsh"]
VolumeChoice = Literal["quieter", "comfortable", "louder"]


def _midband_rms(audio: np.ndarray, sample_rate_hz: int) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    mid = bandpass_filter(mono, lowcut_hz=300.0, highcut_hz=2000.0, sample_rate_hz=sample_rate_hz)
    return compute_rms(mid)


def _match_midband(audio: np.ndarray, ref: np.ndarray, sr: int) -> np.ndarray:
    ref_r, cur_r = _midband_rms(ref, sr), _midband_rms(audio, sr)
    if ref_r > 1e-8 and cur_r > 1e-8:
        scaled = np.asarray(audio, dtype=np.float64) * (ref_r / cur_r)
    else:
        scaled = audio
    return soft_limit(scaled, ceiling=1.0).astype(np.float32, copy=False)


def _loud_p90_rms(audio: np.ndarray, sr: int) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    win = max(1, int(round(0.05 * sr)))
    n_frames = mono.size // win
    if n_frames == 0:
        return compute_rms(mono)
    frame_rms = np.sqrt(np.mean(np.square(mono[: n_frames * win].reshape(n_frames, win)), axis=1))
    peak = float(np.max(frame_rms))
    if peak <= 1e-8:
        return 0.0
    active = frame_rms[frame_rms >= peak * 0.05]
    return float(np.percentile(active, 90)) if active.size > 0 else peak


def _match_peak_loud(audio: np.ndarray, ref: np.ndarray, sr: int) -> np.ndarray:
    ref_r, cur_r = _loud_p90_rms(ref, sr), _loud_p90_rms(audio, sr)
    if ref_r > 1e-8 and cur_r > 1e-8:
        scaled = np.asarray(audio, dtype=np.float64) * (ref_r / cur_r)
    else:
        scaled = audio
    return soft_limit(scaled, ceiling=1.0).astype(np.float32, copy=False)


def _build_dynamic_mono(
    mono: np.ndarray, sr: int, quiet_db: float = -12.0, gap_sec: float = 0.25
) -> np.ndarray:
    src = np.asarray(mono, dtype=np.float64)
    if src.size == 0:
        return src.copy()
    gap = np.zeros(max(0, int(round(gap_sec * sr))), dtype=np.float64)
    return np.concatenate((src, gap, src * (10.0 ** (quiet_db / 20.0))))


def _select_alternating_pool(
    repository: StimulusRepository, *, include_sibilants: bool
) -> list[Stimulus]:
    previews = repository.manifest.by_type("preview")
    seen = {s.id for s in previews}
    extras: list[Stimulus] = []
    if include_sibilants:
        extras = [
            s
            for s in repository.manifest.stimuli
            if s.id not in seen
            and s.test_type in ("minimal_pair", "logatome")
            and (s.freq_band_hz or 0) >= 3000
        ]
        extras.sort(key=lambda s: (-(s.freq_band_hz or 0), s.voice_gender, s.id))
    combined = list(previews) + extras
    if not combined:
        combined = list(repository.manifest.stimuli[:8])
    females = [s for s in combined if s.voice_gender == "female"]
    males = [s for s in combined if s.voice_gender == "male"]
    out: list[Stimulus] = []
    for i in range(max(len(females), len(males))):
        if i < len(females):
            out.append(females[i])
        if i < len(males):
            out.append(males[i])
    return out or combined


def _prepare_stereo(mono: np.ndarray, sr: int) -> np.ndarray:
    return process_speech(
        mono,
        sample_rate_hz=sr,
        preamp_mode="fixed_headroom",
        headroom_dbfs=-6.0,
        ear="binaural",
        fade_ms=FADE_MS,
    )


@dataclass(frozen=True, slots=True)
class ClarityABPrompt:
    """Single blind A/B comparison prompt for automatic clarity tuning."""

    round_index: int
    current_level: float
    candidate_level: float
    higher_side: ABSide
    stimulus_id: str
    audio_a: np.ndarray
    audio_b: np.ndarray
    sample_rate_hz: int


@dataclass(frozen=True, slots=True)
class ClarityABResult:
    """Final result of automatic blind A/B clarity tuning."""

    clarity: float
    rounds: int


class ClarityABSession:
    """Blind A/B staircase growing clarity from 0 upward until improvement stops."""

    def __init__(
        self,
        repository: StimulusRepository,
        base_settings: SoundEnhancerSettings,
        *,
        step: float = 2.0,
        max_level: float = 10.0,
        audio_backend: AudioBackend | None = None,
        seed: int = 42,
    ) -> None:
        self.repository = repository
        self.base_settings = base_settings.model_copy(deep=True)
        self.step = float(step)
        self.max_level = float(max_level)
        self.audio_backend = audio_backend
        self.rng = np.random.default_rng(seed)
        self._pool = _select_alternating_pool(repository, include_sibilants=True)
        if not self._pool:
            raise ValueError("Repository contains no stimuli for clarity tuning")
        self.current_level = 0.0
        self.rounds = 0
        self._current_prompt: ClarityABPrompt | None = None
        self.result: ClarityABResult | None = None

    @property
    def is_finished(self) -> bool:
        return self.result is not None

    @property
    def current_prompt(self) -> ClarityABPrompt | None:
        return self._current_prompt

    def next_prompt(self) -> ClarityABPrompt:
        if self.result is not None:
            raise RuntimeError("Clarity A/B session is already finished")
        if self._current_prompt is not None:
            return self._current_prompt
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        stim = self._pool[self.rounds % len(self._pool)]
        stereo_in = _prepare_stereo(self.repository.load_audio(stim.id), sr)
        baseline = self._render_clarity(stereo_in, 0.0, sr, ref=None)
        candidate = min(self.max_level, round(self.current_level + self.step, 2))
        cur_audio = self._render_clarity(stereo_in, self.current_level, sr, ref=baseline)
        cand_audio = self._render_clarity(stereo_in, candidate, sr, ref=baseline)
        higher_side: ABSide = "A" if int(self.rng.integers(0, 2)) == 0 else "B"
        audio_a, audio_b = (
            (cand_audio, cur_audio) if higher_side == "A" else (cur_audio, cand_audio)
        )
        self._current_prompt = ClarityABPrompt(
            round_index=self.rounds,
            current_level=self.current_level,
            candidate_level=candidate,
            higher_side=higher_side,
            stimulus_id=stim.id,
            audio_a=audio_a,
            audio_b=audio_b,
            sample_rate_hz=sr,
        )
        return self._current_prompt

    def play_variant(self, side: ABSide, *, blocking: bool = False) -> np.ndarray:
        prompt = self.next_prompt()
        audio = prompt.audio_a if side == "A" else prompt.audio_b
        if self.audio_backend is not None:
            self.audio_backend.play(audio, sample_rate_hz=prompt.sample_rate_hz, blocking=blocking)
        return audio

    def submit_response(self, choice: ClarityChoice) -> ClarityABResult | None:
        if self._current_prompt is None:
            raise RuntimeError("No active clarity A/B prompt; call next_prompt() first")
        prompt = self._current_prompt
        self._current_prompt = None
        self.rounds += 1
        if choice == prompt.higher_side:
            self.current_level = prompt.candidate_level
            if self.current_level >= self.max_level:
                self.result = ClarityABResult(clarity=self.current_level, rounds=self.rounds)
                return self.result
            return None
        self.result = ClarityABResult(clarity=self.current_level, rounds=self.rounds)
        return self.result

    def _render_clarity(
        self, stereo_in: np.ndarray, level: float, sr: int, *, ref: np.ndarray | None
    ) -> np.ndarray:
        cfg = self.base_settings.model_copy(
            update={"enabled": True, "clarity": level, "dynamic_boost": 0.0, "volume_db": 0.0}
        )
        rendered = apply_enhancer(stereo_in, cfg, sample_rate_hz=sr)
        return _match_midband(rendered, ref if ref is not None else stereo_in, sr)


@dataclass(frozen=True, slots=True)
class DynamicBoostPrompt:
    """Single prompt for automatic quiet-speech WDRC tuning."""

    round_index: int
    level: float
    stimulus_id: str
    audio: np.ndarray
    sample_rate_hz: int


@dataclass(frozen=True, slots=True)
class DynamicBoostResult:
    """Final result of automatic dynamic boost tuning."""

    dynamic_boost: float
    rounds: int


class DynamicBoostSession:
    """Steps dynamic boost from 0 upward on loud->quiet dynamic speech phrases."""

    def __init__(
        self,
        repository: StimulusRepository,
        base_settings: SoundEnhancerSettings,
        *,
        step: float = 2.0,
        back_step: float = 1.0,
        max_level: float = 10.0,
        audio_backend: AudioBackend | None = None,
        seed: int = 42,
    ) -> None:
        self.repository = repository
        self.base_settings = base_settings.model_copy(deep=True)
        self.step = float(step)
        self.back_step = float(back_step)
        self.max_level = float(max_level)
        self.audio_backend = audio_backend
        self.rng = np.random.default_rng(seed)
        self._pool = _select_alternating_pool(repository, include_sibilants=False)
        if not self._pool:
            raise ValueError("Repository contains no stimuli for dynamic boost tuning")
        self.current_level = 0.0
        self.rounds = 0
        self._current_prompt: DynamicBoostPrompt | None = None
        self.result: DynamicBoostResult | None = None

    @property
    def is_finished(self) -> bool:
        return self.result is not None

    @property
    def current_prompt(self) -> DynamicBoostPrompt | None:
        return self._current_prompt

    def next_prompt(self) -> DynamicBoostPrompt:
        if self.result is not None:
            raise RuntimeError("Dynamic boost session is already finished")
        if self._current_prompt is not None:
            return self._current_prompt
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        stim = self._pool[self.rounds % len(self._pool)]
        dyn_mono = _build_dynamic_mono(self.repository.load_audio(stim.id), sr)
        stereo_in = _prepare_stereo(dyn_mono, sr)
        base_cfg = self.base_settings.model_copy(
            update={"enabled": True, "dynamic_boost": 0.0, "volume_db": 0.0}
        )
        baseline = apply_enhancer(stereo_in, base_cfg, sample_rate_hz=sr)
        cur_cfg = base_cfg.model_copy(update={"dynamic_boost": self.current_level})
        audio = _match_peak_loud(
            apply_enhancer(stereo_in, cur_cfg, sample_rate_hz=sr), baseline, sr
        )
        self._current_prompt = DynamicBoostPrompt(
            round_index=self.rounds,
            level=self.current_level,
            stimulus_id=stim.id,
            audio=audio,
            sample_rate_hz=sr,
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = False) -> DynamicBoostPrompt:
        prompt = self.next_prompt()
        if self.audio_backend is not None:
            self.audio_backend.play(
                prompt.audio, sample_rate_hz=prompt.sample_rate_hz, blocking=blocking
            )
        return prompt

    def submit_response(self, choice: DynamicChoice) -> DynamicBoostResult | None:
        if self._current_prompt is None:
            raise RuntimeError("No active dynamic boost prompt; call next_prompt() first")
        self._current_prompt = None
        self.rounds += 1
        if choice == "too_quiet":
            if self.current_level < self.max_level:
                self.current_level = min(self.max_level, round(self.current_level + self.step, 2))
                return None
            self.result = DynamicBoostResult(dynamic_boost=self.max_level, rounds=self.rounds)
            return self.result
        if choice == "too_harsh":
            self.current_level = max(0.0, round(self.current_level - self.back_step, 2))
        self.result = DynamicBoostResult(dynamic_boost=self.current_level, rounds=self.rounds)
        return self.result


@dataclass(frozen=True, slots=True)
class VolumeComfortPrompt:
    """Single prompt for automatic comfortable volume selection (no dB shown to user)."""

    round_index: int
    volume_db: float
    stimulus_id: str
    audio: np.ndarray
    sample_rate_hz: int


@dataclass(frozen=True, slots=True)
class VolumeComfortResult:
    """Final result of automatic comfortable volume tuning."""

    volume_db: float
    rounds: int


class VolumeComfortSession:
    """Adaptive staircase converging on comfortable output level without raw sliders."""

    def __init__(
        self,
        repository: StimulusRepository,
        base_settings: SoundEnhancerSettings,
        *,
        start_db: float = -4.0,
        coarse_step_db: float = 2.0,
        fine_step_db: float = 1.0,
        min_db: float = -18.0,
        max_db: float = 12.0,
        audio_backend: AudioBackend | None = None,
        seed: int = 42,
    ) -> None:
        self.repository = repository
        self.base_settings = base_settings.model_copy(deep=True)
        self.coarse_step_db = float(coarse_step_db)
        self.fine_step_db = float(fine_step_db)
        self.min_db = float(min_db)
        self.max_db = float(max_db)
        self.audio_backend = audio_backend
        self.rng = np.random.default_rng(seed)
        self._pool = _select_alternating_pool(repository, include_sibilants=False)
        if not self._pool:
            raise ValueError("Repository contains no stimuli for volume tuning")
        self.current_db = round(max(self.min_db, min(self.max_db, float(start_db))), 2)
        self.step_db = self.coarse_step_db
        self._prev_direction: int | None = None
        self.rounds = 0
        self._current_prompt: VolumeComfortPrompt | None = None
        self.result: VolumeComfortResult | None = None

    @property
    def is_finished(self) -> bool:
        return self.result is not None

    @property
    def current_prompt(self) -> VolumeComfortPrompt | None:
        return self._current_prompt

    def next_prompt(self) -> VolumeComfortPrompt:
        if self.result is not None:
            raise RuntimeError("Volume comfort session is already finished")
        if self._current_prompt is not None:
            return self._current_prompt
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        stim = self._pool[self.rounds % len(self._pool)]
        stereo_in = _prepare_stereo(self.repository.load_audio(stim.id), sr)
        cfg = self.base_settings.model_copy(update={"enabled": True, "volume_db": self.current_db})
        audio = apply_enhancer(stereo_in, cfg, sample_rate_hz=sr)
        self._current_prompt = VolumeComfortPrompt(
            round_index=self.rounds,
            volume_db=self.current_db,
            stimulus_id=stim.id,
            audio=audio,
            sample_rate_hz=sr,
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = False) -> VolumeComfortPrompt:
        prompt = self.next_prompt()
        if self.audio_backend is not None:
            self.audio_backend.play(
                prompt.audio, sample_rate_hz=prompt.sample_rate_hz, blocking=blocking
            )
        return prompt

    def submit_response(self, choice: VolumeChoice) -> VolumeComfortResult | None:
        if self._current_prompt is None:
            raise RuntimeError("No active volume comfort prompt; call next_prompt() first")
        self._current_prompt = None
        self.rounds += 1
        if choice == "comfortable":
            self.result = VolumeComfortResult(volume_db=self.current_db, rounds=self.rounds)
            return self.result
        direction = 1 if choice == "louder" else -1
        if self._prev_direction is not None and direction != self._prev_direction:
            self.step_db = self.fine_step_db
        self._prev_direction = direction
        self.current_db = round(
            max(self.min_db, min(self.max_db, self.current_db + direction * self.step_db)), 2
        )
        return None


COMBINED_AB_PRESETS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (2.5, 2.0),
    (5.0, 4.0),
    (7.5, 6.0),
    (9.5, 8.0),
)


@dataclass(frozen=True, slots=True)
class ClarityDynamicABPrompt:
    """Single blind A/B comparison tuning clarity and dynamic boost together."""

    round_index: int
    current_pair: tuple[float, float]
    candidate_pair: tuple[float, float]
    higher_side: ABSide
    stimulus_id: str
    audio_a: np.ndarray
    audio_b: np.ndarray
    sample_rate_hz: int


@dataclass(frozen=True, slots=True)
class ClarityDynamicABResult:
    """Final result of combined clarity + dynamic boost A/B comparison."""

    clarity: float
    dynamic_boost: float
    rounds: int


class ClarityDynamicABSession:
    """Short blind A/B comparison stepping clarity and dynamic boost jointly."""

    def __init__(
        self,
        repository: StimulusRepository,
        base_settings: SoundEnhancerSettings,
        *,
        presets: tuple[tuple[float, float], ...] = COMBINED_AB_PRESETS,
        audio_backend: AudioBackend | None = None,
        seed: int = 42,
    ) -> None:
        if len(presets) < 2:
            raise ValueError("Need at least 2 combined presets for A/B comparison")
        self.repository = repository
        self.base_settings = base_settings.model_copy(deep=True)
        self.presets = presets
        self.audio_backend = audio_backend
        self.rng = np.random.default_rng(seed)
        self._pool = _select_alternating_pool(repository, include_sibilants=True)
        if not self._pool:
            raise ValueError("Repository contains no stimuli for combined A/B tuning")
        self._preset_index = 0
        self.rounds = 0
        self._current_prompt: ClarityDynamicABPrompt | None = None
        self.result: ClarityDynamicABResult | None = None

    @property
    def is_finished(self) -> bool:
        return self.result is not None

    @property
    def current_prompt(self) -> ClarityDynamicABPrompt | None:
        return self._current_prompt

    def next_prompt(self) -> ClarityDynamicABPrompt:
        if self.result is not None:
            raise RuntimeError("Combined A/B session is already finished")
        if self._current_prompt is not None:
            return self._current_prompt
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        stim = self._pool[self.rounds % len(self._pool)]
        dyn_mono = _build_dynamic_mono(self.repository.load_audio(stim.id), sr)
        stereo_in = _prepare_stereo(dyn_mono, sr)
        baseline = self._render_pair(stereo_in, self.presets[0], sr, ref=None)
        cur_pair = self.presets[self._preset_index]
        cand_pair = self.presets[min(self._preset_index + 1, len(self.presets) - 1)]
        cur_audio = self._render_pair(stereo_in, cur_pair, sr, ref=baseline)
        cand_audio = self._render_pair(stereo_in, cand_pair, sr, ref=baseline)
        higher_side: ABSide = "A" if int(self.rng.integers(0, 2)) == 0 else "B"
        audio_a, audio_b = (
            (cand_audio, cur_audio) if higher_side == "A" else (cur_audio, cand_audio)
        )
        self._current_prompt = ClarityDynamicABPrompt(
            round_index=self.rounds,
            current_pair=cur_pair,
            candidate_pair=cand_pair,
            higher_side=higher_side,
            stimulus_id=stim.id,
            audio_a=audio_a,
            audio_b=audio_b,
            sample_rate_hz=sr,
        )
        return self._current_prompt

    def play_variant(self, side: ABSide, *, blocking: bool = False) -> np.ndarray:
        prompt = self.next_prompt()
        audio = prompt.audio_a if side == "A" else prompt.audio_b
        if self.audio_backend is not None:
            self.audio_backend.play(audio, sample_rate_hz=prompt.sample_rate_hz, blocking=blocking)
        return audio

    def submit_response(self, choice: ClarityChoice) -> ClarityDynamicABResult | None:
        if self._current_prompt is None:
            raise RuntimeError("No active combined A/B prompt; call next_prompt() first")
        prompt = self._current_prompt
        self._current_prompt = None
        self.rounds += 1
        if choice == prompt.higher_side:
            self._preset_index = min(self._preset_index + 1, len(self.presets) - 1)
            if self._preset_index >= len(self.presets) - 1:
                c, d = self.presets[self._preset_index]
                self.result = ClarityDynamicABResult(clarity=c, dynamic_boost=d, rounds=self.rounds)
                return self.result
            return None
        c, d = self.presets[self._preset_index]
        self.result = ClarityDynamicABResult(clarity=c, dynamic_boost=d, rounds=self.rounds)
        return self.result

    def _render_pair(
        self,
        stereo_in: np.ndarray,
        pair: tuple[float, float],
        sr: int,
        *,
        ref: np.ndarray | None,
    ) -> np.ndarray:
        clarity, dyn = pair
        cfg = self.base_settings.model_copy(
            update={"enabled": True, "clarity": clarity, "dynamic_boost": dyn, "volume_db": 0.0}
        )
        rendered = apply_enhancer(stereo_in, cfg, sample_rate_hz=sr)
        return _match_midband(rendered, ref if ref is not None else stereo_in, sr)
