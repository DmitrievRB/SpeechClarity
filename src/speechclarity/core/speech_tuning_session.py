"""Express 4-AFC sibilant/consonant speech tuning session (no UI, no Qt)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import FADE_MS, HEADROOM_DBFS, MAX_REPLAYS_PER_TRIAL, SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import (
    EarChannel,
    EarMode,
    EarSide,
    SoundEnhancerSettings,
    Stimulus,
    VoiceGender,
)
from speechclarity.dsp.enhancer import apply_enhancer
from speechclarity.dsp.filters import apply_fade
from speechclarity.dsp.mixer import pan_mono_to_stereo
from speechclarity.dsp.noise import generate_pink_noise, scale_noise_to_snr

DEFAULT_SPEECH_TUNING_BANDS_HZ: tuple[int, ...] = (2000, 3000, 4000, 6000)


class ReplayLimitExceededError(RuntimeError):
    """Raised when a user tries to replay a trial beyond max_replays."""


@dataclass(frozen=True, slots=True)
class SpeechTuningConfig:
    """Configuration for express 4-AFC consonant/sibilant tuning."""

    bands_hz: tuple[int, ...] = DEFAULT_SPEECH_TUNING_BANDS_HZ
    trials_per_band_per_ear: int = 4
    min_choices: int = 3
    max_choices: int = 4
    speech_level_dbfs: float = HEADROOM_DBFS
    pink_noise_snr_db: float | None = None
    max_replays: int = MAX_REPLAYS_PER_TRIAL
    fade_ms: float = FADE_MS
    low_accuracy_threshold: float = 0.75
    very_low_accuracy_threshold: float = 0.5
    moderate_boost_db: float = 1.5
    strong_boost_db: float = 2.0
    overboost_cut_db: float = -1.0
    overboost_gain_threshold_db: float = 6.0
    max_delta_db: float = 4.0
    min_gain_db: float = -12.0
    max_gain_db: float = 12.0

    def __post_init__(self) -> None:
        if self.trials_per_band_per_ear < 1:
            raise ValueError("trials_per_band_per_ear must be >= 1")
        if not (2 <= self.min_choices <= self.max_choices):
            raise ValueError("Need 2 <= min_choices <= max_choices")
        if self.max_replays < 0:
            raise ValueError("max_replays must be >= 0")
        if self.max_delta_db <= 0.0:
            raise ValueError("max_delta_db must be > 0")
        if self.min_gain_db > self.max_gain_db:
            raise ValueError("min_gain_db must be <= max_gain_db")


@dataclass(frozen=True, slots=True)
class SpeechTuningPrompt:
    """Single 4-AFC closed-set speech tuning stimulus prompt."""

    trial_index: int
    total_trials: int
    ear: EarChannel
    band_hz: int
    voice_gender: VoiceGender
    stimulus_id: str
    target_text: str
    choices: tuple[str, ...]
    replays_used: int
    max_replays: int
    audio: np.ndarray
    sample_rate_hz: int

    @property
    def can_replay(self) -> bool:
        return self.replays_used < self.max_replays


@dataclass(frozen=True, slots=True)
class SpeechTuningTrial:
    """Recorded listener response for one 4-AFC trial."""

    trial_index: int
    ear: EarChannel
    band_hz: int
    voice_gender: VoiceGender
    stimulus_id: str
    target_text: str
    choices: tuple[str, ...]
    user_response: str
    is_correct: bool
    replays_used: int = 0


@dataclass(frozen=True, slots=True)
class BandTuningAdjustment:
    """Per-ear, per-band summary of 4-AFC accuracy and resulting EQ delta."""

    ear: EarSide
    band_hz: int
    trials_count: int
    correct_count: int
    accuracy: float
    initial_gain_db: float
    new_gain_db: float
    delta_db: float
    changed: bool
    reason: str
    confusion_matrix: dict[str, dict[str, int]]


@dataclass(frozen=True, slots=True)
class SpeechTuningReport:
    """Structured report and refined EQ settings after completing 4-AFC tuning."""

    adjustments: tuple[BandTuningAdjustment, ...]
    changed_bands: tuple[BandTuningAdjustment, ...]
    tuned_settings: SoundEnhancerSettings
    total_trials: int
    overall_accuracy: float
    summary_text: str


class SpeechTuningSession:
    """Runs express per-ear 4-AFC consonant tuning over draft L/R EQ."""

    def __init__(
        self,
        repository: StimulusRepository,
        *,
        draft_settings: SoundEnhancerSettings | None = None,
        baseline_eq_db: dict[EarSide, dict[int, float]] | None = None,
        ear_mode: EarMode = "separate",
        config: SpeechTuningConfig | None = None,
        audio_backend: AudioBackend | None = None,
        seed: int = 42,
    ) -> None:
        self.repository = repository
        self.draft_settings = (
            draft_settings.model_copy(deep=True)
            if draft_settings is not None
            else SoundEnhancerSettings()
        )
        self.baseline_eq_db: dict[EarSide, dict[int, float]] = (
            {
                "left": dict(baseline_eq_db["left"]),
                "right": dict(baseline_eq_db["right"]),
            }
            if baseline_eq_db is not None
            else {
                "left": dict(self.draft_settings.eq_left_db),
                "right": dict(self.draft_settings.eq_right_db),
            }
        )
        self.ear_mode: EarMode = ear_mode
        self.config = config or SpeechTuningConfig()
        self.audio_backend = audio_backend
        self.rng = np.random.default_rng(seed)

        available = set(repository.available_bands())
        self.bands_hz: tuple[int, ...] = tuple(b for b in self.config.bands_hz if b in available)
        if not self.bands_hz:
            raise ValueError(
                f"No requested tuning bands {self.config.bands_hz} found in repository"
            )

        self.ears: list[EarChannel] = ["left", "right"] if ear_mode == "separate" else ["binaural"]
        self._schedule: list[tuple[EarChannel, int, VoiceGender]] = [
            (ear, band_hz, "female" if round_idx % 2 == 0 else "male")
            for ear in self.ears
            for round_idx in range(self.config.trials_per_band_per_ear)
            for band_hz in self.bands_hz
        ]
        self._cursor = 0
        self._group_cursors: dict[tuple[int, VoiceGender], int] = {}
        self.trials: list[SpeechTuningTrial] = []
        self._current_prompt: SpeechTuningPrompt | None = None

    @property
    def total_trials(self) -> int:
        return len(self._schedule)

    @property
    def is_finished(self) -> bool:
        return self._cursor >= len(self._schedule) and self._current_prompt is None

    @property
    def current_prompt(self) -> SpeechTuningPrompt | None:
        return self._current_prompt

    def progress_fraction(self) -> float:
        if not self._schedule:
            return 1.0
        return max(0.0, min(1.0, len(self.trials) / len(self._schedule)))

    def next_trial(self) -> SpeechTuningPrompt:
        """Prepare the next 4-AFC trial or return the currently active prompt."""
        if self._current_prompt is not None:
            return self._current_prompt
        if self._cursor >= len(self._schedule):
            raise RuntimeError("Speech tuning session is already finished")

        ear, band_hz, voice = self._schedule[self._cursor]
        target, choice_stims = self._pick_choices(band_hz, voice)
        audio = self._render_stimulus(target.id, ear=ear)
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        self._current_prompt = SpeechTuningPrompt(
            trial_index=self._cursor,
            total_trials=len(self._schedule),
            ear=ear,
            band_hz=band_hz,
            voice_gender=voice,
            stimulus_id=target.id,
            target_text=target.text,
            choices=tuple(s.text for s in choice_stims),
            replays_used=0,
            max_replays=self.config.max_replays,
            audio=audio,
            sample_rate_hz=sr,
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = True) -> SpeechTuningPrompt:
        """Prepare if needed and play the current prompt via audio_backend."""
        return self._play_prompt(self.next_trial(), blocking=blocking)

    def replay_current(self, *, blocking: bool = True) -> SpeechTuningPrompt:
        """Replay the active prompt at most config.max_replays times."""
        if self._current_prompt is None:
            raise RuntimeError("No active speech tuning trial to replay")
        prompt = self._current_prompt
        if not prompt.can_replay:
            raise ReplayLimitExceededError(
                f"Replay limit ({prompt.max_replays}) reached for trial {prompt.trial_index}"
            )
        updated = replace(prompt, replays_used=prompt.replays_used + 1)
        self._current_prompt = updated
        return self._play_prompt(updated, blocking=blocking)

    def submit_response(self, user_response: str) -> SpeechTuningTrial:
        """Score the listener's closed-set selection and advance the schedule."""
        if self._current_prompt is None:
            raise RuntimeError("No active speech tuning trial; call next_trial() first")

        prompt = self._current_prompt
        self._current_prompt = None
        normalized = user_response.strip().lower()
        target_norm = prompt.target_text.strip().lower()
        is_correct = bool(normalized) and normalized == target_norm

        record = SpeechTuningTrial(
            trial_index=prompt.trial_index,
            ear=prompt.ear,
            band_hz=prompt.band_hz,
            voice_gender=prompt.voice_gender,
            stimulus_id=prompt.stimulus_id,
            target_text=prompt.target_text,
            choices=prompt.choices,
            user_response=normalized,
            is_correct=is_correct,
            replays_used=prompt.replays_used,
        )
        self.trials.append(record)
        self._cursor += 1
        return record

    def build_report(self) -> SpeechTuningReport:
        """Compute deterministic error-matrix EQ refinements and structured summary."""
        adjustments: list[BandTuningAdjustment] = []
        new_left = dict(self.draft_settings.eq_left_db)
        new_right = dict(self.draft_settings.eq_right_db)

        for ear in self.ears:
            target_sides: list[EarSide] = ["left", "right"] if ear == "binaural" else [ear]
            for band_hz in self.bands_hz:
                band_trials = [t for t in self.trials if t.ear == ear and t.band_hz == band_hz]
                for side in target_sides:
                    adj = self._compute_band_adjustment(side, band_hz, band_trials)
                    adjustments.append(adj)
                    if side == "left":
                        new_left[band_hz] = adj.new_gain_db
                    else:
                        new_right[band_hz] = adj.new_gain_db

        tuned = self.draft_settings.model_copy(
            update={"eq_left_db": new_left, "eq_right_db": new_right}
        )
        changed = tuple(adj for adj in adjustments if adj.changed)
        total = len(self.trials)
        overall_acc = (
            round(sum(1 for t in self.trials if t.is_correct) / total, 3) if total else 1.0
        )
        return SpeechTuningReport(
            adjustments=tuple(adjustments),
            changed_bands=changed,
            tuned_settings=tuned,
            total_trials=total,
            overall_accuracy=overall_acc,
            summary_text=_format_summary(adjustments, changed),
        )

    def _play_prompt(self, prompt: SpeechTuningPrompt, *, blocking: bool) -> SpeechTuningPrompt:
        if self.audio_backend is not None:
            self.audio_backend.play(
                prompt.audio, sample_rate_hz=prompt.sample_rate_hz, blocking=blocking
            )
        return prompt

    def _render_stimulus(self, stimulus_id: str, *, ear: EarChannel) -> np.ndarray:
        sr = self.repository.sample_rate_hz or SAMPLE_RATE_HZ
        mono = self.repository.load_audio(stimulus_id)
        quiet = mono * (10.0 ** (float(self.config.speech_level_dbfs) / 20.0))
        if self.config.pink_noise_snr_db is not None and quiet.size > 0:
            noise = generate_pink_noise(quiet.shape[0], sample_rate_hz=sr, rng=self.rng)
            quiet = quiet + scale_noise_to_snr(quiet, noise, self.config.pink_noise_snr_db)
        faded = apply_fade(quiet, fade_ms=self.config.fade_ms, sample_rate_hz=sr)
        stereo_in = pan_mono_to_stereo(faded, ear=ear)
        eq_only = self.draft_settings.model_copy(
            update={"enabled": True, "clarity": 0.0, "dynamic_boost": 0.0, "volume_db": 0.0}
        )
        return apply_enhancer(stereo_in, eq_only, sample_rate_hz=sr)

    def _pick_choices(
        self, band_hz: int, voice_gender: VoiceGender
    ) -> tuple[Stimulus, list[Stimulus]]:
        band_stims = [
            s
            for s in self.repository.manifest.by_band(band_hz, voice_gender)
            if s.test_type in ("minimal_pair", "logatome")
        ]
        if not band_stims:
            band_stims = [
                s
                for s in self.repository.manifest.by_band(band_hz, None)
                if s.test_type in ("minimal_pair", "logatome")
            ]
        groups: dict[str, list[Stimulus]] = {}
        for stim in band_stims:
            groups.setdefault(stim.pair_group or stim.id, []).append(stim)
        group_names = sorted(groups)
        if not group_names:
            raise ValueError(f"No speech tuning stimuli for band={band_hz} Hz")

        key = (band_hz, voice_gender)
        cursor = self._group_cursors.get(key, 0)
        self._group_cursors[key] = cursor + 1
        chosen_group = groups[group_names[cursor % len(group_names)]]

        target = chosen_group[int(self.rng.integers(0, len(chosen_group)))]
        selected: list[Stimulus] = [target]
        seen_texts = {target.text.strip().lower()}

        same_group_rest = [s for s in chosen_group if s.text.strip().lower() not in seen_texts]
        for idx in self.rng.permutation(len(same_group_rest)):
            if len(selected) >= self.config.max_choices:
                break
            cand = same_group_rest[int(idx)]
            norm = cand.text.strip().lower()
            if norm not in seen_texts:
                selected.append(cand)
                seen_texts.add(norm)

        if len(selected) < self.config.min_choices:
            target_count = (
                self.config.max_choices if len(chosen_group) == 2 else self.config.min_choices
            )
            extras = [s for s in band_stims if s.text.strip().lower() not in seen_texts]
            extras.sort(
                key=lambda s: (abs(len(s.text) - len(target.text)), float(self.rng.random()))
            )
            for cand in extras:
                if len(selected) >= min(self.config.max_choices, target_count):
                    break
                norm = cand.text.strip().lower()
                if norm not in seen_texts:
                    selected.append(cand)
                    seen_texts.add(norm)

        if len(selected) < self.config.min_choices:
            fallback = [
                s
                for s in self.repository.manifest.stimuli
                if s.test_type in ("minimal_pair", "logatome")
                and s.voice_gender == voice_gender
                and s.text.strip().lower() not in seen_texts
            ]
            for idx in self.rng.permutation(len(fallback)):
                if len(selected) >= self.config.min_choices:
                    break
                cand = fallback[int(idx)]
                norm = cand.text.strip().lower()
                if norm not in seen_texts:
                    selected.append(cand)
                    seen_texts.add(norm)

        order = self.rng.permutation(len(selected))
        return target, [selected[int(i)] for i in order]

    def _compute_band_adjustment(
        self,
        side: EarSide,
        band_hz: int,
        trials: list[SpeechTuningTrial],
    ) -> BandTuningAdjustment:
        cfg = self.config
        side_eq = (
            self.draft_settings.eq_left_db if side == "left" else self.draft_settings.eq_right_db
        )
        initial_gain = float(side_eq.get(band_hz, 0.0))
        baseline_gain = float(self.baseline_eq_db[side].get(band_hz, initial_gain))
        matrix: dict[str, dict[str, int]] = {}
        for trial in trials:
            expected = trial.target_text.strip().lower()
            actual = trial.user_response or "<unheard>"
            row = matrix.setdefault(expected, {})
            row[actual] = row.get(actual, 0) + 1

        total = len(trials)
        correct = sum(1 for t in trials if t.is_correct)
        accuracy = round(correct / total, 3) if total > 0 else 1.0

        if total == 0:
            raw_delta, reason = 0.0, "Полоса не тестировалась"
        elif accuracy < cfg.very_low_accuracy_threshold:
            raw_delta, reason = cfg.strong_boost_db, "Низкая разборчивость (<50%)"
        elif accuracy < cfg.low_accuracy_threshold:
            raw_delta, reason = cfg.moderate_boost_db, "Сниженная разборчивость (<75%)"
        elif accuracy == 1.0 and initial_gain >= cfg.overboost_gain_threshold_db:
            raw_delta, reason = cfg.overboost_cut_db, "100% точность при высоком усилении"
        else:
            raw_delta, reason = 0.0, "Разборчивость в норме"

        candidate = initial_gain + raw_delta
        min_allowed = max(cfg.min_gain_db, baseline_gain - cfg.max_delta_db)
        max_allowed = min(cfg.max_gain_db, baseline_gain + cfg.max_delta_db)
        new_gain = round(max(min_allowed, min(max_allowed, candidate)), 2)
        delta = round(new_gain - initial_gain, 2)
        return BandTuningAdjustment(
            ear=side,
            band_hz=band_hz,
            trials_count=total,
            correct_count=correct,
            accuracy=accuracy,
            initial_gain_db=round(initial_gain, 2),
            new_gain_db=new_gain,
            delta_db=delta,
            changed=abs(delta) >= 1e-6,
            reason=reason,
            confusion_matrix=matrix,
        )


def _format_summary(
    adjustments: list[BandTuningAdjustment],
    changed: tuple[BandTuningAdjustment, ...],
) -> str:
    if not adjustments:
        return "Речевая доводка не выполнялась."
    if not changed:
        return "Речевая доводка: разборчивость стабильна, корректировки EQ не потребовались."
    lines = ["Итоги экспресс-доводки согласных (4-AFC):"]
    for adj in changed:
        ear_label = "Лев." if adj.ear == "left" else "Прав."
        lines.append(
            f"- {ear_label} {adj.band_hz} Гц: {adj.initial_gain_db:+.1f} -> "
            f"{adj.new_gain_db:+.1f} дБ ({adj.delta_db:+.1f} дБ, "
            f"точность {adj.accuracy:.0%}, {adj.reason})"
        )
    return "\n".join(lines)
