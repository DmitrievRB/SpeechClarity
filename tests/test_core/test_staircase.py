"""Tests for AdaptiveStaircase dynamic step sizes, clamping, and stopping rules."""

from __future__ import annotations

import pytest

from speechclarity.core.staircase import AdaptiveStaircase, StaircaseConfig


@pytest.mark.parametrize(
    (
        "case_id",
        "true_threshold",
        "start_level",
        "min_level",
        "max_level",
        "tolerance",
        "max_trials",
    ),
    [
        ("baseline_ax_dip", 14.0, 0.0, 0.0, 24.0, 1.5, 18),
        ("high_ax_dip", 18.0, 0.0, 0.0, 24.0, 1.5, 18),
        ("near_min_bound", 0.0, 0.0, 0.0, 24.0, 0.5, 18),
        ("near_max_bound", 22.0, 0.0, 0.0, 24.0, 2.0, 18),
        ("descending_start", 12.0, 20.0, 0.0, 24.0, 1.5, 18),
        ("short_budget", 16.0, 0.0, 0.0, 24.0, 2.0, 14),
    ],
)
def test_staircase_converges_within_budget(
    case_id: str,
    true_threshold: float,
    start_level: float,
    min_level: float,
    max_level: float,
    tolerance: float,
    max_trials: int,
) -> None:
    sc = AdaptiveStaircase(
        StaircaseConfig(
            start_level=start_level,
            min_level=min_level,
            max_level=max_level,
            step_sizes=(4.0, 2.0, 1.0),
            n_down=2,
            n_up=1,
            max_trials=max_trials,
            max_reversals=4,
            min_level_streak_to_stop=3,
        )
    )
    while not sc.is_finished:
        is_correct = sc.current_level >= true_threshold
        sc.record_response(is_correct)

    assert sc.trials_completed <= max_trials, case_id
    assert abs(sc.estimated_threshold() - true_threshold) <= tolerance, case_id


def test_staircase_dynamic_step_shrinks_on_reversals() -> None:
    sc = AdaptiveStaircase(
        StaircaseConfig(
            start_level=0.0,
            min_level=0.0,
            max_level=24.0,
            step_sizes=(4.0, 2.0, 1.0),
            n_down=2,
            n_up=1,
            max_trials=18,
            max_reversals=4,
        )
    )
    assert sc.current_step == 4.0
    # Step up to 20.0 dB
    for _ in range(5):
        sc.record_response(False)
    assert sc.current_level == 20.0
    assert sc.current_step == 4.0

    # Two correct responses trigger reversal 1 (up -> down) and shrink step to 2.0 dB
    sc.record_response(True)
    sc.record_response(True)
    assert len(sc.reversals) == 1
    assert sc.current_step == 2.0
    assert sc.current_level == 18.0

    # Error at 18.0 triggers reversal 2 (down -> up) and shrinks step to 1.0 dB
    sc.record_response(False)
    assert len(sc.reversals) == 2
    assert sc.current_step == 1.0
    assert sc.current_level == 19.0


def test_staircase_stops_early_on_min_level_streak() -> None:
    sc = AdaptiveStaircase(
        StaircaseConfig(start_level=0.0, min_level=0.0, max_level=24.0, min_level_streak_to_stop=3)
    )
    for _ in range(3):
        sc.record_response(True)
    assert sc.is_finished
    assert sc.trials_completed == 3
    assert sc.estimated_threshold() == 0.0
    with pytest.raises(RuntimeError):
        sc.record_response(True)


def test_staircase_din_negative_snr_convergence() -> None:
    true_srt = -6.0
    sc = AdaptiveStaircase(
        StaircaseConfig(
            start_level=4.0,
            min_level=-24.0,
            max_level=20.0,
            step_sizes=(4.0, 2.0, 1.0),
            n_down=1,
            n_up=1,
            max_trials=20,
            max_reversals=6,
            min_level_streak_to_stop=None,
        )
    )
    while not sc.is_finished:
        sc.record_response(sc.current_level >= true_srt)

    assert sc.trials_completed <= 20
    assert abs(sc.estimated_threshold() - true_srt) <= 1.0


def test_staircase_stops_early_on_max_level_streak() -> None:
    sc = AdaptiveStaircase(
        StaircaseConfig(
            start_level=16.0,
            min_level=0.0,
            max_level=24.0,
            step_sizes=(4.0, 2.0, 1.0),
            max_trials=14,
            max_level_streak_to_stop=2,
        )
    )
    # 16 -> 20 -> 24 (not yet at ceiling for the trial itself)
    sc.record_response(False)
    sc.record_response(False)
    assert sc.current_level == 24.0
    assert not sc.is_finished
    # Two consecutive misses AT max_level trigger early stop
    sc.record_response(False)
    assert not sc.is_finished
    sc.record_response(False)
    assert sc.is_finished
    assert sc.trials_completed == 4
    assert sc.estimated_threshold() == 24.0
    with pytest.raises(RuntimeError):
        sc.record_response(False)


def test_staircase_config_validation() -> None:
    with pytest.raises(ValueError):
        StaircaseConfig(start_level=30.0, min_level=0.0, max_level=24.0)
    with pytest.raises(ValueError):
        StaircaseConfig(step_sizes=(0.0,))
    with pytest.raises(ValueError):
        StaircaseConfig(n_down=0)
    with pytest.raises(ValueError):
        StaircaseConfig(max_level_streak_to_stop=0)
