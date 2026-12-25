"""Adaptive staircase algorithm with dynamic step sizes and stopping rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Direction = Literal["up", "down"]


@dataclass(frozen=True, slots=True)
class StaircaseConfig:
    """Configuration for an adaptive psychophysical staircase."""

    start_level: float = 0.0
    min_level: float = 0.0
    max_level: float = 24.0
    step_sizes: tuple[float, ...] = (4.0, 2.0, 1.0)
    n_down: int = 2
    n_up: int = 1
    max_trials: int = 18
    max_reversals: int = 4
    min_level_streak_to_stop: int | None = 3
    max_level_streak_to_stop: int | None = None
    stable_reversals_window: int = 4

    def __post_init__(self) -> None:
        if self.min_level > self.max_level:
            raise ValueError(f"min_level ({self.min_level}) > max_level ({self.max_level})")
        if not (self.min_level <= self.start_level <= self.max_level):
            raise ValueError(
                f"start_level ({self.start_level}) must be within "
                f"[{self.min_level}, {self.max_level}]"
            )
        if not self.step_sizes or any(step <= 0.0 for step in self.step_sizes):
            raise ValueError(f"step_sizes must be non-empty positive floats, got {self.step_sizes}")
        if self.n_down < 1 or self.n_up < 1:
            raise ValueError("n_down and n_up must be >= 1")
        if self.max_trials < 1 or self.max_reversals < 1:
            raise ValueError("max_trials and max_reversals must be >= 1")
        if self.min_level_streak_to_stop is not None and self.min_level_streak_to_stop < 1:
            raise ValueError("min_level_streak_to_stop must be >= 1 when set")
        if self.max_level_streak_to_stop is not None and self.max_level_streak_to_stop < 1:
            raise ValueError("max_level_streak_to_stop must be >= 1 when set")


@dataclass(frozen=True, slots=True)
class StaircaseTrialRecord:
    """Single step recorded by AdaptiveStaircase."""

    trial_number: int
    level: float
    is_correct: bool


@dataclass
class AdaptiveStaircase:
    """Transformed up-down adaptive staircase (e.g., 1-up/1-down or 1-up/2-down).

    Convention: higher levels are easier (higher SNR in DIN, higher EQ boost in AX).
    Incorrect responses step up toward ``max_level``; ``n_down`` consecutive correct
    responses step down toward ``min_level``.
    """

    config: StaircaseConfig
    current_level: float = field(init=False)
    step_index: int = field(default=0, init=False)
    correct_streak: int = field(default=0, init=False)
    incorrect_streak: int = field(default=0, init=False)
    min_level_correct_streak: int = field(default=0, init=False)
    max_level_incorrect_streak: int = field(default=0, init=False)
    last_direction: Direction | None = field(default=None, init=False)
    reversals: list[float] = field(default_factory=list, init=False)
    history: list[StaircaseTrialRecord] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.current_level = float(self.config.start_level)

    @property
    def current_step(self) -> float:
        return self.config.step_sizes[self.step_index]

    @property
    def trials_completed(self) -> int:
        return len(self.history)

    @property
    def is_finished(self) -> bool:
        if len(self.history) >= self.config.max_trials:
            return True
        if len(self.reversals) >= self.config.max_reversals:
            return True
        streak_limit = self.config.min_level_streak_to_stop
        if streak_limit is not None and self.min_level_correct_streak >= streak_limit:
            return True
        max_streak = self.config.max_level_streak_to_stop
        return max_streak is not None and self.max_level_incorrect_streak >= max_streak

    def record_response(self, is_correct: bool) -> float:
        """Record one response and return the next stimulus level."""
        if self.is_finished:
            raise RuntimeError("Cannot record response on a finished staircase")

        trial_level = self.current_level
        self.history.append(
            StaircaseTrialRecord(
                trial_number=len(self.history) + 1,
                level=trial_level,
                is_correct=is_correct,
            )
        )

        if is_correct:
            self._handle_correct(trial_level)
        else:
            self._handle_incorrect(trial_level)

        return self.current_level

    def _handle_correct(self, trial_level: float) -> None:
        self.incorrect_streak = 0
        self.max_level_incorrect_streak = 0
        self.correct_streak += 1
        if abs(trial_level - self.config.min_level) <= 1e-9:
            self.min_level_correct_streak += 1
        else:
            self.min_level_correct_streak = 0

        if self.correct_streak < self.config.n_down:
            return

        self.correct_streak = 0
        if self.last_direction == "up":
            self.reversals.append(trial_level)
            self._shrink_step()

        next_level = max(self.config.min_level, round(trial_level - self.current_step, 6))
        if next_level < trial_level:
            self.last_direction = "down"
        self.current_level = next_level

    def _handle_incorrect(self, trial_level: float) -> None:
        self.correct_streak = 0
        self.min_level_correct_streak = 0
        if abs(trial_level - self.config.max_level) <= 1e-9:
            self.max_level_incorrect_streak += 1
        else:
            self.max_level_incorrect_streak = 0
        self.incorrect_streak += 1

        if self.incorrect_streak < self.config.n_up:
            return

        self.incorrect_streak = 0
        if self.last_direction == "down":
            self.reversals.append(trial_level)
            self._shrink_step()

        next_level = min(self.config.max_level, round(trial_level + self.current_step, 6))
        if next_level > trial_level:
            self.last_direction = "up"
        self.current_level = next_level

    def _shrink_step(self) -> None:
        if self.step_index < len(self.config.step_sizes) - 1:
            self.step_index += 1

    def estimated_threshold(self) -> float:
        """Estimate threshold from stable reversals or floor streak."""
        streak_limit = self.config.min_level_streak_to_stop
        if streak_limit is not None and self.min_level_correct_streak >= streak_limit:
            return round(self.config.min_level, 2)
        max_streak = self.config.max_level_streak_to_stop
        if max_streak is not None and self.max_level_incorrect_streak >= max_streak:
            return round(self.config.max_level, 2)

        if self.reversals:
            # Skip the initial coarse reversal once at least 3 reversals exist.
            tail = self.reversals[1:] if len(self.reversals) >= 3 else self.reversals
            window = tail[-self.config.stable_reversals_window :]
            return round(sum(window) / len(window), 2)

        if self.history:
            recent = [record.level for record in self.history[-3:]]
            return round(sum(recent) / len(recent), 2)

        return round(self.current_level, 2)
