"""Tests for analyzer metrics, HearingProfile assembly, virtual listener convergence, and CLI."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from speechclarity.config import DATASET_DIR, PROJECT_ROOT
from speechclarity.core.analyzer import (
    build_hearing_profile,
    compute_confidence_score,
    compute_false_alarm_rate,
    recommended_gain_for_threshold,
)
from speechclarity.core.simulator import (
    BUILTIN_LISTENER_PROFILES,
    VirtualListenerProfile,
    run_simulated_session,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import AXTrial, DINTrial, HearingProfile, SessionSettings


def _load_cli_smoke():
    tools_dir = str(PROJECT_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import cli_smoke

    return cli_smoke


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _make_catch_trials(total: int, false_alarms: int) -> list[AXTrial]:
    trials: list[AXTrial] = []
    for idx in range(total):
        is_fa = idx < false_alarms
        trials.append(
            AXTrial(
                trial_index=idx,
                ear="left",
                band_hz=4000,
                voice_gender="female",
                stimulus_a_id="female_4000_sa",
                stimulus_b_id="female_4000_sa",
                is_same_pair=True,
                user_answer="different" if is_fa else "same",
                is_correct=not is_fa,
                gain_db=0.0,
                replays_used=0,
            )
        )
    return trials


@pytest.mark.parametrize(
    (
        "case_id",
        "threshold_db",
        "catch_total",
        "catch_fa",
        "expect_zero_gain",
        "min_conf",
        "max_conf",
    ),
    [
        ("perfect_detection", 0.5, 20, 0, True, 0.95, 1.0),
        ("deadband_boundary", 2.5, 16, 1, True, 0.85, 1.0),
        ("moderate_dip_moderate_fa", 12.0, 14, 2, False, 0.70, 0.92),
        ("severe_dip_low_fa", 18.0, 20, 1, False, 0.85, 1.0),
        ("high_false_alarm", 6.0, 20, 8, False, 0.35, 0.65),
    ],
)
def test_analyzer_metrics_parametrized(
    case_id: str,
    threshold_db: float,
    catch_total: int,
    catch_fa: int,
    expect_zero_gain: bool,
    min_conf: float,
    max_conf: float,
) -> None:
    gain = recommended_gain_for_threshold(threshold_db)
    assert (gain == 0.0) is expect_zero_gain, case_id

    catch_trials = _make_catch_trials(catch_total, catch_fa)
    fa_rate = compute_false_alarm_rate(catch_trials)
    assert fa_rate == pytest.approx(catch_fa / catch_total, abs=1e-4), case_id

    confidence = compute_confidence_score(catch_trials, converged_fraction=1.0)
    assert min_conf <= confidence <= max_conf, case_id


def test_build_hearing_profile_binaural_expands_left_and_right() -> None:
    settings = SessionSettings(ear_mode="binaural", bands_hz=[500, 4000])
    din_trials = [
        DINTrial(
            trial_index=0,
            ear="binaural",
            target_digits="123",
            user_response="123",
            snr_db=-4.0,
            is_correct=True,
        )
    ]
    ax_trials = _make_catch_trials(4, 0)
    profile = build_hearing_profile(
        settings,
        din_trials,
        ax_trials,
        staircase_thresholds={
            ("binaural", 500, "combined"): 0.0,
            ("binaural", 4000, "combined"): 18.0,
        },
        din_srt_db=-4.5,
    )
    assert len(profile.bands) == 4
    ears = {(b.ear, b.band_hz): b for b in profile.bands}
    assert ears[("left", 4000)].recommended_gain_db == ears[("right", 4000)].recommended_gain_db
    assert ears[("left", 4000)].recommended_gain_db > 0.0
    assert ears[("left", 500)].recommended_gain_db == 0.0


def test_virtual_listener_4khz_dip_converges_within_budget(repo: StimulusRepository) -> None:
    listener = BUILTIN_LISTENER_PROFILES["dip_4khz_left"]
    settings = SessionSettings(ear_mode="separate", separate_voice_staircases=False)
    result = run_simulated_session(repo, listener, settings, seed=42)

    assert result.converged_fraction == pytest.approx(1.0)
    assert all(count <= 18 for count in result.ax_staircase_trials.values())

    catch_total = sum(1 for t in result.ax_trials if t.is_same_pair)
    catch_ratio = catch_total / len(result.ax_trials)
    assert 0.25 <= catch_ratio <= 0.30

    assert result.profile.metrics.din_srt_db_snr is not None
    assert abs(result.profile.metrics.din_srt_db_snr - listener.din_srt_db) <= 2.0
    assert result.profile.metrics.confidence_score >= 0.80

    band_map = {(b.ear, b.band_hz): b for b in result.profile.bands}
    left_4k = band_map[("left", 4000)]
    right_4k = band_map[("right", 4000)]
    left_1k = band_map[("left", 1000)]

    assert abs(left_4k.threshold_db - 18.0) <= 2.5
    assert left_4k.recommended_gain_db >= 5.0
    assert right_4k.threshold_db <= 2.5
    assert right_4k.recommended_gain_db == 0.0
    assert left_1k.threshold_db <= 2.5


@pytest.mark.parametrize(
    "profile_name",
    ["normal_hearing", "high_freq_sloping", "asymmetric_3k_4k"],
)
def test_virtual_listener_profiles_converge_and_preserve_order(
    repo: StimulusRepository,
    profile_name: str,
) -> None:
    listener: VirtualListenerProfile = BUILTIN_LISTENER_PROFILES[profile_name]
    result = run_simulated_session(repo, listener, SessionSettings(), seed=77)
    assert result.converged_fraction >= 0.9
    band_map = {(b.ear, b.band_hz): b for b in result.profile.bands}
    for ear in ("left", "right"):
        for band_hz in (500, 1000, 2000, 3000, 4000, 6000):
            expected = listener.target_threshold(ear, band_hz)
            measured = band_map[(ear, band_hz)].threshold_db
            assert abs(measured - expected) <= 4.0


def test_unreliable_guesser_has_high_false_alarm_and_low_confidence(
    repo: StimulusRepository,
) -> None:
    listener = BUILTIN_LISTENER_PROFILES["unreliable_guesser"]
    result = run_simulated_session(repo, listener, SessionSettings(), seed=99)
    assert result.profile.metrics.false_alarm_rate is not None
    assert result.profile.metrics.false_alarm_rate >= 0.18
    assert result.profile.metrics.confidence_score <= 0.78


def test_cli_smoke_writes_valid_hearing_profile(tmp_path: Path) -> None:
    cli_smoke = _load_cli_smoke()
    out_path = tmp_path / "profile.json"
    exit_code = cli_smoke.main(
        ["--profile", "dip_4khz_left", "--telephone", "--output", str(out_path)]
    )
    assert exit_code == 0
    assert out_path.exists()
    loaded = HearingProfile.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert loaded.settings.telephone_filter_300_3400hz is True
    assert len(loaded.bands) == 12
