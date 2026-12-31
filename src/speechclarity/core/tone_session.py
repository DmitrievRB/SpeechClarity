"""Sequential pure-tone hearing threshold sweep with Hughson-Westlake & catch trials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import DEFAULT_HEADPHONES_MODEL, SAMPLE_RATE_HZ
from speechclarity.core.tone_math import (
    ISO226_OFFSET_DB,
    build_half_gain_profile,
    generate_pulsed_tone,
    generate_silence_prompt,
)
from speechclarity.domain.models import EarChannel, EarMode, HearingProfile

__all__ = [
    "ISO226_OFFSET_DB",
    "TonePhase",
    "TonePrompt",
    "ToneSweepConfig",
    "ToneSweepSession",
    "generate_pulsed_tone",
]

TonePhase = Literal["ascending", "refining"]


@dataclass(frozen=True, slots=True)
class ToneSweepConfig:
    """Configuration for sequential per-ear Hughson-Westlake tone threshold sweep."""

    bands_hz: tuple[int, ...] = (1000, 2000, 3000, 4000, 6000, 8000, 500)
    start_dbfs: float = -48.0
    min_dbfs: float = -60.0
    max_dbfs: float = -2.0
    coarse_step_db: float = 8.0
    fine_down_db: float = 10.0
    fine_up_db: float = 5.0
    max_fine_steps: int = 10
    hw_required_hits: int = 2
    hw_min_ratio: float = 2.0 / 3.0
    catch_trials_count: int | None = None
    catch_delay_min_sec: float = 0.3
    catch_delay_max_sec: float = 0.8
    retest_1khz: bool | None = None
    seed: int = 42
    sample_rate_hz: int = SAMPLE_RATE_HZ
    pulse_duration_sec: float = 0.18
    pulse_gap_sec: float = 0.08
    pulse_count: int = 3
    fade_ms: float = 20.0


@dataclass(frozen=True, slots=True)
class TonePrompt:
    """Single pulsed tone (or silent catch trial) presented to the listener."""

    step_index: int
    total_steps: int
    ear: EarChannel
    band_index_in_ear: int
    bands_per_ear: int
    band_hz: int
    level_dbfs: float
    phase: TonePhase
    audio: np.ndarray
    sample_rate_hz: int
    last_change_note: str = ""
    is_catch_trial: bool = False
    is_retest: bool = False
    pre_delay_ms: int = 0


@dataclass(frozen=True, slots=True)
class _ScheduleItem:
    ear: EarChannel
    band_index_in_ear: int
    band_hz: int
    is_retest: bool = False
    is_catch_trial: bool = False


class ToneSweepSession:
    """Per-ear tone sweep with Hughson-Westlake up-down, catch trials, and 1 kHz retest."""

    def __init__(
        self,
        *,
        ear_mode: EarMode = "separate",
        config: ToneSweepConfig | None = None,
        audio_backend: AudioBackend | None = None,
    ) -> None:
        self.ear_mode: EarMode = ear_mode
        self.config = config or ToneSweepConfig()
        self.audio_backend = audio_backend
        self._rng = np.random.default_rng(self.config.seed)
        self.ears: list[EarChannel] = ["left", "right"] if ear_mode == "separate" else ["binaural"]

        do_retest = (
            self.config.retest_1khz
            if self.config.retest_1khz is not None
            else (1000 in self.config.bands_hz and len(self.config.bands_hz) >= 5)
        )
        base_items: list[_ScheduleItem] = []
        for ear in self.ears:
            for idx, band_hz in enumerate(self.config.bands_hz, start=1):
                base_items.append(_ScheduleItem(ear, idx, band_hz))
            if do_retest and 1000 in self.config.bands_hz:
                base_items.append(
                    _ScheduleItem(ear, len(self.config.bands_hz), 1000, is_retest=True)
                )

        if self.config.catch_trials_count is not None:
            n_catch = max(0, int(self.config.catch_trials_count))
        elif len(self.config.bands_hz) >= 5:
            n_catch = int(self._rng.integers(3, 5))  # 3 or 4 silent catch trials
        else:
            n_catch = 0

        self._schedule = self._insert_catch_trials(base_items, n_catch)
        self._use_random_delay = n_catch > 0
        self._cursor = 0
        self._current_level = float(self.config.start_dbfs)
        self._phase: TonePhase = "ascending"
        self._last_direction: Literal["up", "down"] = "up"
        self._ascending_hits: dict[float, int] = {}
        self._ascending_total: dict[float, int] = {}
        self._last_heard_dbfs: float | None = None
        self._fine_steps = 0
        self._last_change_note = "Начальный уровень"
        self.thresholds_dbfs: dict[tuple[EarChannel, int], float] = {}
        self.retest_thresholds_dbfs: dict[tuple[EarChannel, int], float] = {}
        self.retest_deltas_db: dict[EarChannel, float] = {}
        self.hw_history: dict[tuple[EarChannel, int], dict[float, tuple[int, int]]] = {}
        self.catch_trials_total = 0
        self.catch_false_alarms = 0
        self.last_was_false_alarm = False
        self._current_prompt: TonePrompt | None = None

    def _insert_catch_trials(
        self, base_items: list[_ScheduleItem], n_catch: int
    ) -> list[_ScheduleItem]:
        if n_catch <= 0 or len(base_items) < 2:
            return list(base_items)
        # Distribute catch slots evenly with small jitter; never index 0.
        slots: list[int] = []
        span = max(1, len(base_items) - 1)
        for k in range(n_catch):
            anchor = 1 + int(round((k + 0.5) * span / n_catch))
            slots.append(max(1, min(len(base_items) - 1, anchor)))
        out = list(base_items)
        for offset, pos in enumerate(sorted(slots)):
            ref = out[min(pos + offset, len(out) - 1)]
            out.insert(
                pos + offset,
                _ScheduleItem(
                    ear=ref.ear,
                    band_index_in_ear=ref.band_index_in_ear,
                    band_hz=ref.band_hz,
                    is_catch_trial=True,
                ),
            )
        return out

    @property
    def total_steps(self) -> int:
        return len(self._schedule)

    @property
    def is_finished(self) -> bool:
        return self._cursor >= len(self._schedule)

    @property
    def current_prompt(self) -> TonePrompt | None:
        return self._current_prompt

    @property
    def false_alarm_rate(self) -> float | None:
        if self.catch_trials_total <= 0:
            return None
        return round(self.catch_false_alarms / self.catch_trials_total, 3)

    def _sample_delay_sec(self, *, is_catch: bool) -> float:
        if not is_catch and not self._use_random_delay:
            return 0.0
        lo = max(0.0, float(self.config.catch_delay_min_sec))
        hi = max(lo, float(self.config.catch_delay_max_sec))
        return float(self._rng.uniform(lo, hi))

    def next_prompt(self) -> TonePrompt:
        """Build or return the active prompt for the current schedule slot."""
        if self._current_prompt is not None:
            return self._current_prompt
        if self.is_finished:
            raise RuntimeError("Tone sweep session is already finished")

        item = self._schedule[self._cursor]
        delay_sec = self._sample_delay_sec(is_catch=item.is_catch_trial)
        if item.is_catch_trial:
            audio = generate_silence_prompt(
                sample_rate_hz=self.config.sample_rate_hz,
                pulse_duration_sec=self.config.pulse_duration_sec,
                pulse_gap_sec=self.config.pulse_gap_sec,
                pulse_count=self.config.pulse_count,
                pre_delay_sec=delay_sec,
            )
        else:
            audio = generate_pulsed_tone(
                item.band_hz,
                self._current_level,
                ear=item.ear,
                sample_rate_hz=self.config.sample_rate_hz,
                pulse_duration_sec=self.config.pulse_duration_sec,
                pulse_gap_sec=self.config.pulse_gap_sec,
                pulse_count=self.config.pulse_count,
                fade_ms=self.config.fade_ms,
                pre_delay_sec=delay_sec,
            )
        self._current_prompt = TonePrompt(
            step_index=self._cursor + 1,
            total_steps=len(self._schedule),
            ear=item.ear,
            band_index_in_ear=item.band_index_in_ear,
            bands_per_ear=len(self.config.bands_hz),
            band_hz=item.band_hz,
            level_dbfs=round(self._current_level, 1),
            phase=self._phase,
            audio=audio,
            sample_rate_hz=self.config.sample_rate_hz,
            last_change_note=self._last_change_note,
            is_catch_trial=item.is_catch_trial,
            is_retest=item.is_retest,
            pre_delay_ms=int(round(delay_sec * 1000.0)),
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = False) -> TonePrompt:
        """Ensure active prompt exists and play it via audio_backend."""
        prompt = self.next_prompt()
        if self.audio_backend is not None:
            self.audio_backend.play(
                prompt.audio,
                sample_rate_hz=prompt.sample_rate_hz,
                blocking=blocking,
            )
        return prompt

    def submit_response(self, heard: bool) -> TonePrompt | None:
        """Record 'heard' or 'not heard' using Hughson-Westlake up-down rules."""
        if self.is_finished:
            raise RuntimeError("Tone sweep session is already finished")

        cfg = self.config
        item = self._schedule[self._cursor]
        level = round(self._current_level, 1)
        self._current_prompt = None
        self.last_was_false_alarm = False

        if item.is_catch_trial:
            self.catch_trials_total += 1
            if heard:
                self.catch_false_alarms += 1
                self.last_was_false_alarm = True
                self._last_change_note = "Ложная проба тишины"
            else:
                self._last_change_note = "Проверка тишины пройдена"
            self._cursor += 1
            return None if self.is_finished else self.next_prompt()

        if self._phase == "ascending":
            if not heard:
                if level >= cfg.max_dbfs - 1e-6:
                    self._finish_item(item, cfg.max_dbfs, "Зафиксирован максимум")
                else:
                    new_level = min(cfg.max_dbfs, round(level + cfg.coarse_step_db, 1))
                    self._current_level = new_level
                    self._last_direction = "up"
                    self._last_change_note = f"Громче: +{new_level - level:.0f} дБ"
            else:
                self._last_heard_dbfs = level
                if level <= cfg.min_dbfs + 1e-6:
                    self._finish_item(item, cfg.min_dbfs, "Слышно на минимуме")
                else:
                    self._ascending_hits[level] = self._ascending_hits.get(level, 0) + 1
                    self._ascending_total[level] = self._ascending_total.get(level, 0) + 1
                    self._phase = "refining"
                    self._fine_steps = 0
                    new_level = max(cfg.min_dbfs, round(level - cfg.fine_down_db, 1))
                    self._current_level = new_level
                    self._last_direction = "down"
                    self._last_change_note = f"Уточнение: −{level - new_level:.0f} дБ"
        else:
            self._fine_steps += 1
            if heard:
                self._last_heard_dbfs = level
                if self._last_direction == "up":
                    hits = self._ascending_hits.get(level, 0) + 1
                    total = self._ascending_total.get(level, 0) + 1
                    self._ascending_hits[level] = hits
                    self._ascending_total[level] = total
                    if hits >= cfg.hw_required_hits and (hits / total) >= cfg.hw_min_ratio:
                        self._finish_item(item, level, "Порог подтверждён (Хьюсон–Уэстлейк)")
                        return None if self.is_finished else self.next_prompt()
                if self._fine_steps >= cfg.max_fine_steps or level <= cfg.min_dbfs + 1e-6:
                    est = self._resolve_hw_threshold(fallback=level)
                    self._finish_item(item, est, "Граница зафиксирована")
                else:
                    new_level = max(cfg.min_dbfs, round(level - cfg.fine_down_db, 1))
                    self._current_level = new_level
                    self._last_direction = "down"
                    self._last_change_note = f"Уточнение: −{level - new_level:.0f} дБ"
            else:
                if self._last_direction == "up":
                    self._ascending_total[level] = self._ascending_total.get(level, 0) + 1
                if self._fine_steps >= cfg.max_fine_steps or level >= cfg.max_dbfs - 1e-6:
                    fallback = self._last_heard_dbfs if self._last_heard_dbfs is not None else level
                    est = self._resolve_hw_threshold(fallback=fallback)
                    self._finish_item(item, est, "Граница зафиксирована")
                else:
                    new_level = min(cfg.max_dbfs, round(level + cfg.fine_up_db, 1))
                    self._current_level = new_level
                    self._last_direction = "up"
                    self._last_change_note = f"Уточнение: +{new_level - level:.0f} дБ"

        return None if self.is_finished else self.next_prompt()

    def _resolve_hw_threshold(self, *, fallback: float) -> float:
        strong = [
            lvl
            for lvl, hits in self._ascending_hits.items()
            if hits >= self.config.hw_required_hits
            and hits / max(1, self._ascending_total.get(lvl, 1)) >= self.config.hw_min_ratio
        ]
        if strong:
            return min(strong)
        half = [
            lvl
            for lvl, hits in self._ascending_hits.items()
            if hits / max(1, self._ascending_total.get(lvl, 1)) >= 0.5
        ]
        if half:
            return min(half)
        return round(float(fallback), 1)

    def _finish_item(self, item: _ScheduleItem, threshold_dbfs: float, note: str) -> None:
        thr = round(float(threshold_dbfs), 1)
        if not item.is_retest:
            self.hw_history[(item.ear, item.band_hz)] = {
                lvl: (self._ascending_hits.get(lvl, 0), tot)
                for lvl, tot in self._ascending_total.items()
            }
            self.thresholds_dbfs[(item.ear, item.band_hz)] = thr
        else:
            self.retest_thresholds_dbfs[(item.ear, item.band_hz)] = thr
            orig = self.thresholds_dbfs.get((item.ear, item.band_hz))
            if orig is not None:
                self.retest_deltas_db[item.ear] = round(abs(thr - orig), 1)
                self.thresholds_dbfs[(item.ear, item.band_hz)] = round(0.5 * (orig + thr), 1)
            else:
                self.thresholds_dbfs[(item.ear, item.band_hz)] = thr
        self._cursor += 1
        self._current_level = float(self.config.start_dbfs)
        self._phase = "ascending"
        self._last_direction = "up"
        self._ascending_hits = {}
        self._ascending_total = {}
        self._last_heard_dbfs = None
        self._fine_steps = 0
        self._last_change_note = f"{note} → следующая частота"

    def progress_fraction(self) -> float:
        if not self._schedule or self.is_finished:
            return 1.0
        span = max(1.0, self.config.max_dbfs - self.config.start_dbfs)
        if self._phase == "ascending":
            intra = 0.5 * max(0.0, min(1.0, (self._current_level - self.config.start_dbfs) / span))
        else:
            intra = 0.5 + 0.5 * min(1.0, self._fine_steps / max(1, self.config.max_fine_steps))
        return max(0.0, min(1.0, (self._cursor + intra) / len(self._schedule)))

    def build_profile(self, headphones_model: str = DEFAULT_HEADPHONES_MODEL) -> HearingProfile:
        """Assemble half-gain HearingProfile with catch-trial and retest confidence."""
        fa_rate = self.false_alarm_rate
        confidence = 1.0
        if fa_rate is not None:
            confidence -= 0.5 * fa_rate
        for delta in self.retest_deltas_db.values():
            if delta > 10.0:
                confidence -= 0.15
        confidence = max(0.1, min(1.0, confidence))
        return build_half_gain_profile(
            self.thresholds_dbfs,
            ears=self.ears,
            bands_hz=self.config.bands_hz,
            ear_mode=self.ear_mode,
            headphones_model=headphones_model,
            false_alarm_rate=fa_rate,
            confidence_score=confidence,
        )
