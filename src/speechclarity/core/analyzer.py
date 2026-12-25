"""Post-session analysis: thresholds, recommended EQ gains, false alarms, HearingProfile."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from speechclarity.core.ax_session import StaircaseKey, StaircaseVoice
from speechclarity.domain.models import (
    AXTrial,
    BandResult,
    DINTrial,
    HearingProfile,
    ProfileExportSettings,
    ProfileMetrics,
    SessionSettings,
)


def recommended_gain_for_threshold(
    threshold_db: float,
    *,
    deadband_db: float = 2.5,
    compensation_ratio: float = 0.4,
    max_gain_db: float = 12.0,
) -> float:
    """Compute safe partial-compensation EQ boost (dB) from an AX threshold."""
    if threshold_db <= deadband_db:
        return 0.0
    raw = (threshold_db - deadband_db) * compensation_ratio
    return round(min(max_gain_db, max(0.0, raw)), 1)


def compute_false_alarm_rate(ax_trials: Sequence[AXTrial]) -> float | None:
    """Compute P('different' | same-pair catch trial), or None if no catch trials."""
    catch_trials = [t for t in ax_trials if t.is_same_pair]
    if not catch_trials:
        return None
    false_alarms = sum(1 for t in catch_trials if t.user_answer == "different")
    return round(false_alarms / len(catch_trials), 4)


def compute_confidence_score(
    ax_trials: Sequence[AXTrial],
    *,
    converged_fraction: float = 1.0,
) -> float:
    """Compute reliability score in [0.0, 1.0] from catch trials and convergence."""
    if not ax_trials:
        return 0.0

    fa_rate = compute_false_alarm_rate(ax_trials)
    if fa_rate is None:
        catch_factor = 0.7
    else:
        catch_factor = max(0.0, 1.0 - 1.5 * fa_rate)

    clamped_conv = max(0.0, min(1.0, converged_fraction))
    score = 0.85 * catch_factor + 0.15 * clamped_conv
    return round(max(0.0, min(1.0, score)), 2)


def compute_din_srt(din_trials: Sequence[DINTrial]) -> float | None:
    """Fallback SRT estimate directly from DINTrial history."""
    if not din_trials:
        return None
    tail = din_trials[-min(8, len(din_trials)) :]
    return round(sum(t.snr_db for t in tail) / len(tail), 2)


def _infer_thresholds_from_trials(
    ax_trials: Sequence[AXTrial],
    settings: SessionSettings,
) -> dict[StaircaseKey, float]:
    grouped: dict[StaircaseKey, list[AXTrial]] = {}
    for trial in ax_trials:
        if trial.is_same_pair:
            continue
        sc_voice: StaircaseVoice = (
            trial.voice_gender if settings.separate_voice_staircases else "combined"
        )
        key: StaircaseKey = (trial.ear, trial.band_hz, sc_voice)
        grouped.setdefault(key, []).append(trial)

    thresholds: dict[StaircaseKey, float] = {}
    for key, trials in grouped.items():
        tail = trials[-min(4, len(trials)) :]
        thresholds[key] = round(sum(t.gain_db for t in tail) / len(tail), 2)
    return thresholds


def build_hearing_profile(
    settings: SessionSettings,
    din_trials: Sequence[DINTrial],
    ax_trials: Sequence[AXTrial],
    *,
    staircase_thresholds: Mapping[StaircaseKey, float] | None = None,
    din_srt_db: float | None = None,
    converged_fraction: float = 1.0,
    timestamp: datetime | None = None,
    initial_system_volume_percent: float | None = None,
    speech_threshold_volume_percent: float | None = None,
    speech_threshold_db: float | None = None,
    test_volume_percent: float | None = None,
    test_volume_db: float | None = None,
) -> HearingProfile:
    """Assemble validated HearingProfile contract from session outputs."""
    thresholds = (
        dict(staircase_thresholds)
        if staircase_thresholds is not None
        else _infer_thresholds_from_trials(ax_trials, settings)
    )
    resolved_srt = din_srt_db if din_srt_db is not None else compute_din_srt(din_trials)
    fa_rate = compute_false_alarm_rate(ax_trials)
    confidence = compute_confidence_score(ax_trials, converged_fraction=converged_fraction)

    bands: list[BandResult] = []
    for (ear, band_hz, voice_gender), threshold_db in sorted(
        thresholds.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2]),
    ):
        rec_gain = recommended_gain_for_threshold(threshold_db)
        target_ears: list[Literal["left", "right"]] = (
            ["left", "right"] if ear == "binaural" else [ear]
        )
        for target_ear in target_ears:
            bands.append(
                BandResult(
                    band_hz=band_hz,
                    ear=target_ear,
                    voice_gender=voice_gender,
                    threshold_db=round(float(threshold_db), 2),
                    recommended_gain_db=rec_gain,
                )
            )

    return HearingProfile(
        timestamp=timestamp or datetime.now(UTC),
        headphones_model=settings.headphones_model,
        settings=ProfileExportSettings(
            telephone_filter_300_3400hz=settings.telephone_filter_300_3400hz,
            ear_mode=settings.ear_mode,
        ),
        metrics=ProfileMetrics(
            din_srt_db_snr=resolved_srt,
            confidence_score=confidence,
            false_alarm_rate=fa_rate,
            initial_system_volume_percent=initial_system_volume_percent,
            speech_threshold_volume_percent=speech_threshold_volume_percent,
            speech_threshold_db=speech_threshold_db,
            test_volume_percent=test_volume_percent,
            test_volume_db=test_volume_db,
        ),
        bands=bands,
    )
