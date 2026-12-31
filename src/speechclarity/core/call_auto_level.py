"""Deterministic state machine for 2-stage call volume auto-leveling (no Qt/Win32)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from speechclarity.audio.level_ring import BlockFeatures
from speechclarity.core.speech_level_meter import MeterSnapshot, SpeechLevelMeter
from speechclarity.domain.call_level import CallAutoLevelProfile, CallRecord

CallPhase = Literal["idle", "listening", "provisional", "locked"]
LimitReason = Literal[None, "peak", "noise", "range"]

_PEAK_CEILING_DBFS = -1.8
_NOISE_CEILING_DBFS = -50.0
_TRIM_ABS_MIN_DB = -18.0
_TRIM_ABS_MAX_DB = 18.0
_TOTAL_VOL_MIN_DB = -18.0
_TOTAL_VOL_MAX_DB = 12.0
_DEFAULT_SLEW_DB_PER_SEC = 12.0
_MIN_CONFIDENCE = 0.5
_MIN_LEARNING_ACTIVE_SEC = 8.0
_INITIAL_LEARNING_ALPHA = 0.5
_STEADY_LEARNING_ALPHA = 0.3
_INITIAL_LEARNING_CALLS = 3
_BIAS_LIMIT_DB = 10.0
_LOCKED_DOWN_DEADBAND_DB = 2.5
_LOCKED_PEAK_DOWN_DEADBAND_DB = 1.0
_LOCKED_UP_DEADBAND_DB = 3.5
_LOCKED_MIN_DOWN_ACTIVE_SEC = 2.0
_LOCKED_MIN_UP_ACTIVE_SEC = 3.5
_LOCKED_SLEW_DOWN_DB_PER_SEC = 4.0
_LOCKED_SLEW_UP_DB_PER_SEC = 2.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _round_half_db(value: float) -> float:
    return round(value * 2.0) / 2.0


def _trim_bounds(base_volume_db: float) -> tuple[float, float]:
    trim_min = max(_TRIM_ABS_MIN_DB, _TOTAL_VOL_MIN_DB - base_volume_db)
    trim_max = min(_TRIM_ABS_MAX_DB, _TOTAL_VOL_MAX_DB - base_volume_db)
    if trim_min > trim_max:
        return trim_max, trim_max
    return trim_min, trim_max


def _compute_bounded_trim(
    *,
    ref_pre_db: float,
    active_level_db: float,
    bias_db: float,
    peak_p99_db: float | None,
    post_noise_db: float,
    base_volume_db: float,
) -> tuple[float, LimitReason]:
    raw_trim = (ref_pre_db - active_level_db) + bias_db
    peak_cap = (
        math.inf
        if peak_p99_db is None
        else _PEAK_CEILING_DBFS - (peak_p99_db + base_volume_db)
    )
    noise_cap = max(0.0, _NOISE_CEILING_DBFS - (post_noise_db + base_volume_db))
    trim_min, trim_max = _trim_bounds(base_volume_db)

    if raw_trim > 0.0:
        bounded = min(raw_trim, peak_cap, noise_cap)
    else:
        bounded = min(raw_trim, peak_cap)

    rounded = _round_half_db(bounded)
    target = _clamp(rounded, trim_min, trim_max)

    reason: LimitReason = None
    if target != rounded:
        reason = "range"
    elif raw_trim > 0.0 and noise_cap < raw_trim and noise_cap <= peak_cap:
        reason = "noise"
    elif peak_cap < raw_trim:
        reason = "peak"
    return target, reason


@dataclass(frozen=True, slots=True)
class TrimUpdate:
    """State and gain update emitted after processing frames or user actions."""

    phase: CallPhase
    target_trim_db: float
    ideal_trim_db: float | None
    active_sec: float
    wall_sec: float
    confidence: float
    is_speech_now: bool
    active_level_db: float | None
    post_noise_db: float
    peak_p99_db: float | None
    limit_reason: LimitReason
    message_key: str | None
    user_override: bool


@dataclass(frozen=True, slots=True)
class CallSummary:
    """Summary returned when a call ends (including adaptive bias update status)."""

    active_sec: float
    wall_sec: float
    active_level_db: float | None
    auto_trim_db: float | None
    final_trim_db: float
    had_user_adjust: bool
    learned: bool
    bias_db: float
    learned_calls: int
    record: CallRecord | None


class CallAutoLevelSession:
    """Pure-Python deterministic call volume auto-leveler (time comes only from dt_sec)."""

    def __init__(
        self,
        profile: CallAutoLevelProfile,
        ref_pre_db: float,
        *,
        meter: SpeechLevelMeter | None = None,
        slew_rate_db_per_sec: float = _DEFAULT_SLEW_DB_PER_SEC,
    ) -> None:
        self.profile = profile
        self.ref_pre_db = float(ref_pre_db)
        self._meter = meter if meter is not None else SpeechLevelMeter()
        self.slew_rate_db_per_sec = float(slew_rate_db_per_sec)

        self._phase: CallPhase = "idle"
        self._base_volume_db = 0.0
        self._current_trim_db = 0.0
        self._desired_trim_db = 0.0
        self._auto_reference_trim: float | None = None
        self._locked_active_level_db: float | None = None
        self._limit_reason: LimitReason = None
        self._user_adjusted = False
        self._unrecognized = False
        self._speech_started_wall_sec: float | None = None

    @property
    def phase(self) -> CallPhase:
        return self._phase

    @property
    def current_trim_db(self) -> float:
        return self._current_trim_db

    def set_ref_pre_db(self, ref_pre_db: float) -> None:
        """Update reference speech level without resetting learned bias_db."""
        self.ref_pre_db = float(ref_pre_db)

    def _slew_toward_desired(self, dt_sec: float) -> None:
        if dt_sec <= 0.0:
            return
        diff = self._desired_trim_db - self._current_trim_db
        if self._phase == "locked" and not self._user_adjusted:
            rate = _LOCKED_SLEW_DOWN_DB_PER_SEC if diff < 0.0 else _LOCKED_SLEW_UP_DB_PER_SEC
            rate = min(rate, self.slew_rate_db_per_sec)
        else:
            rate = self.slew_rate_db_per_sec
        max_delta = rate * dt_sec
        if abs(diff) <= max_delta:
            self._current_trim_db = self._desired_trim_db
        else:
            self._current_trim_db += math.copysign(max_delta, diff)

    def _make_update(self, snap: MeterSnapshot) -> TrimUpdate:
        display_level = (
            self._locked_active_level_db
            if self._phase == "locked" and self._locked_active_level_db is not None
            else snap.active_level_db
        )
        return TrimUpdate(
            phase=self._phase,
            target_trim_db=round(self._current_trim_db, 4),
            ideal_trim_db=self._auto_reference_trim,
            active_sec=snap.active_sec,
            wall_sec=snap.wall_sec,
            confidence=snap.confidence,
            is_speech_now=snap.is_speech_now,
            active_level_db=display_level,
            post_noise_db=snap.post_noise_db,
            peak_p99_db=snap.peak_p99_db,
            limit_reason=self._limit_reason,
            message_key="unrecognized" if self._unrecognized else None,
            user_override=self._user_adjusted,
        )

    def start_call(self, base_volume_db: float) -> TrimUpdate:
        """Begin listening for a new call starting cleanly at 0.0 dB trim."""
        self._meter.reset()
        self._base_volume_db = float(base_volume_db)
        self._phase = "listening"
        self._current_trim_db = 0.0
        self._desired_trim_db = 0.0
        self._auto_reference_trim = None
        self._locked_active_level_db = None
        self._limit_reason = None
        self._user_adjusted = False
        self._unrecognized = False
        self._speech_started_wall_sec = None
        return self._make_update(self._meter.snapshot())

    def push_frames(self, frames: BlockFeatures) -> TrimUpdate:
        """Consume metering frames, advance state machine, and apply slew limit."""
        if self._phase == "idle":
            return self._make_update(self._meter.snapshot())

        dt_arr = np.asarray(frames.dt_sec, dtype=np.float64)
        valid_dt = dt_arr[np.isfinite(dt_arr) & (dt_arr > 0.0)]
        batch_dt = float(np.sum(valid_dt)) if valid_dt.size > 0 else 0.0

        snap = self._meter.push(frames)
        if self._phase in ("listening", "provisional"):
            self._evaluate_active_phase(snap)
        elif self._phase == "locked":
            self._evaluate_locked_adaptation(snap)

        self._slew_toward_desired(batch_dt)
        return self._make_update(snap)

    def _evaluate_locked_adaptation(self, snap: MeterSnapshot) -> None:
        if (
            self._user_adjusted
            or self._unrecognized
            or snap.recent_level_db is None
            or snap.recent_active_sec < _LOCKED_MIN_DOWN_ACTIVE_SEC
        ):
            return
        new_target, new_reason = _compute_bounded_trim(
            ref_pre_db=self.ref_pre_db,
            active_level_db=snap.recent_level_db,
            bias_db=self.profile.bias_db,
            peak_p99_db=snap.recent_peak_p99_db,
            post_noise_db=snap.post_noise_db,
            base_volume_db=self._base_volume_db,
        )
        delta = new_target - self._desired_trim_db
        should_lower = delta <= -_LOCKED_DOWN_DEADBAND_DB or (
            new_reason == "peak" and delta <= -_LOCKED_PEAK_DOWN_DEADBAND_DB
        )
        should_raise = (
            delta >= _LOCKED_UP_DEADBAND_DB
            and snap.recent_active_sec >= _LOCKED_MIN_UP_ACTIVE_SEC
        )
        if should_lower or should_raise:
            self._desired_trim_db = new_target
            self._auto_reference_trim = new_target
            self._locked_active_level_db = snap.recent_level_db
            self._limit_reason = new_reason

    def _evaluate_active_phase(self, snap: MeterSnapshot) -> None:
        prof = self.profile
        if self._speech_started_wall_sec is None and snap.active_sec > 0.0:
            self._speech_started_wall_sec = snap.wall_sec

        if (
            snap.active_sec >= prof.lock_active_sec
            and snap.active_level_db is not None
            and snap.confidence >= _MIN_CONFIDENCE
        ):
            target, reason = _compute_bounded_trim(
                ref_pre_db=self.ref_pre_db,
                active_level_db=snap.active_level_db,
                bias_db=prof.bias_db,
                peak_p99_db=snap.peak_p99_db,
                post_noise_db=snap.post_noise_db,
                base_volume_db=self._base_volume_db,
            )
            self._auto_reference_trim = target
            self._locked_active_level_db = snap.active_level_db
            self._desired_trim_db = target
            self._limit_reason = reason
            self._unrecognized = False
            self._phase = "locked"
            return

        if self._speech_started_wall_sec is None:
            # Wait patiently during ringing or silence until speech begins.
            if snap.wall_sec >= prof.max_wait_for_speech_sec:
                self._auto_reference_trim = None
                self._locked_active_level_db = None
                self._desired_trim_db = 0.0
                self._limit_reason = None
                self._unrecognized = True
                self._phase = "locked"
            return

        speech_elapsed = snap.wall_sec - self._speech_started_wall_sec
        if speech_elapsed >= prof.max_wall_sec:
            if (
                snap.active_sec >= prof.provisional_active_sec
                and snap.confidence >= _MIN_CONFIDENCE
                and snap.active_level_db is not None
            ):
                target, reason = _compute_bounded_trim(
                    ref_pre_db=self.ref_pre_db,
                    active_level_db=snap.active_level_db,
                    bias_db=prof.bias_db,
                    peak_p99_db=snap.peak_p99_db,
                    post_noise_db=snap.post_noise_db,
                    base_volume_db=self._base_volume_db,
                )
                self._auto_reference_trim = target
                self._locked_active_level_db = snap.active_level_db
                self._desired_trim_db = target
                self._limit_reason = reason
                self._unrecognized = False
            else:
                self._auto_reference_trim = None
                self._locked_active_level_db = None
                self._desired_trim_db = 0.0
                self._limit_reason = None
                self._unrecognized = True
            self._phase = "locked"
            return

        if snap.active_sec >= prof.provisional_active_sec and snap.active_level_db is not None:
            target, reason = _compute_bounded_trim(
                ref_pre_db=self.ref_pre_db,
                active_level_db=snap.active_level_db,
                bias_db=prof.bias_db,
                peak_p99_db=snap.peak_p99_db,
                post_noise_db=snap.post_noise_db,
                base_volume_db=self._base_volume_db,
            )
            trim_min, trim_max = _trim_bounds(self._base_volume_db)
            self._auto_reference_trim = target
            self._desired_trim_db = _clamp(target * prof.provisional_fraction, trim_min, trim_max)
            self._limit_reason = reason
            self._unrecognized = False
            self._phase = "provisional"

    def user_adjust(self, step_db: float) -> TrimUpdate:
        """Apply immediate manual step (no slew wait) and lock the current call."""
        snap = self._meter.snapshot()
        if self._phase == "idle":
            return self._make_update(snap)

        trim_min, trim_max = _trim_bounds(self._base_volume_db)
        requested = self._current_trim_db + float(step_db)
        new_trim = _clamp(round(requested, 2), trim_min, trim_max)
        self._current_trim_db = new_trim
        self._desired_trim_db = new_trim
        if self._locked_active_level_db is None:
            self._locked_active_level_db = snap.active_level_db
        self._limit_reason = "range" if abs(new_trim - round(requested, 2)) > 1e-6 else None
        self._user_adjusted = True
        self._unrecognized = False
        self._phase = "locked"
        return self._make_update(snap)

    def remeasure(self) -> TrimUpdate:
        """Restart listening from the current trim level (e.g., next caller in queue)."""
        if self._phase == "idle":
            return self._make_update(self._meter.snapshot())

        self._meter.reset()
        self._phase = "listening"
        self._desired_trim_db = self._current_trim_db
        self._auto_reference_trim = None
        self._locked_active_level_db = None
        self._limit_reason = None
        self._user_adjusted = False
        self._unrecognized = False
        self._speech_started_wall_sec = None
        return self._make_update(self._meter.snapshot())

    def end_call(self) -> CallSummary:
        """Finalize call, update adaptive bias if eligible, record history, and return to idle."""
        snap = self._meter.snapshot()
        final_trim = round(self._current_trim_db, 2)
        auto_trim = self._auto_reference_trim
        had_user_adjust = self._user_adjusted
        active_level = (
            self._locked_active_level_db
            if self._locked_active_level_db is not None
            else snap.active_level_db
        )

        learned = False
        if (
            snap.active_sec >= _MIN_LEARNING_ACTIVE_SEC
            and had_user_adjust
            and auto_trim is not None
        ):
            delta = final_trim - auto_trim
            alpha = (
                _INITIAL_LEARNING_ALPHA
                if self.profile.learned_calls < _INITIAL_LEARNING_CALLS
                else _STEADY_LEARNING_ALPHA
            )
            self.profile.bias_db = _clamp(
                round(self.profile.bias_db + alpha * delta, 2),
                -_BIAS_LIMIT_DB,
                _BIAS_LIMIT_DB,
            )
            self.profile.learned_calls += 1
            learned = True

        record: CallRecord | None = None
        if active_level is not None and snap.active_sec > 0.0:
            record = CallRecord(
                active_level_db=round(active_level, 2),
                auto_trim_db=round(auto_trim if auto_trim is not None else 0.0, 2),
                final_trim_db=final_trim,
                active_sec=round(snap.active_sec, 2),
            )
            self.profile.append_record(record)

        self._meter.reset()
        self._phase = "idle"
        self._current_trim_db = 0.0
        self._desired_trim_db = 0.0
        self._auto_reference_trim = None
        self._locked_active_level_db = None
        self._limit_reason = None
        self._user_adjusted = False
        self._unrecognized = False
        self._speech_started_wall_sec = None

        return CallSummary(
            active_sec=snap.active_sec,
            wall_sec=snap.wall_sec,
            active_level_db=active_level,
            auto_trim_db=auto_trim,
            final_trim_db=final_trim,
            had_user_adjust=had_user_adjust,
            learned=learned,
            bias_db=self.profile.bias_db,
            learned_calls=self.profile.learned_calls,
            record=record,
        )
