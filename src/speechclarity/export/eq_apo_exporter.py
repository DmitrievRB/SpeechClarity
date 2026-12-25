"""Equalizer APO preset exporter (equalizer_apo_<headphones>.txt)."""

from __future__ import annotations

from pathlib import Path

from speechclarity.config import RESULTS_DIR
from speechclarity.domain.models import HearingProfile
from speechclarity.export.common import (
    GainAggregation,
    aggregate_ear_band_gains,
    sanitize_filename_part,
    write_export_file,
)

DEFAULT_APO_Q = 1.414


def default_eq_apo_filename(profile: HearingProfile) -> str:
    """Return canonical filename equalizer_apo_<headphones>.txt."""
    token = sanitize_filename_part(profile.headphones_model, fallback="headphones")
    return f"equalizer_apo_{token}.txt"


def _format_filter_line(freq_hz: int, gain_db: float, q: float) -> str:
    clean_gain = 0.0 if abs(gain_db) < 1e-6 else gain_db
    return f"Filter: ON PK Fc {freq_hz} Hz Gain {clean_gain:.1f} dB Q {q:.3f}"


def _collect_filter_lines(
    band_gains: dict[int, float],
    *,
    q: float,
    include_zero_gains: bool,
) -> list[str]:
    lines: list[str] = []
    for freq_hz, gain_db in sorted(band_gains.items()):
        if not include_zero_gains and abs(gain_db) < 1e-6:
            continue
        lines.append(_format_filter_line(freq_hz, gain_db, q))
    return lines


def render_equalizer_apo(
    profile: HearingProfile,
    *,
    q: float = DEFAULT_APO_Q,
    include_zero_gains: bool = False,
    strategy: GainAggregation = "mean",
) -> str:
    """Render Equalizer APO configuration with clipping-safe Preamp and PK filters."""
    if q <= 0.0:
        raise ValueError(f"Q factor must be positive, got {q}")

    per_ear = aggregate_ear_band_gains(profile, strategy=strategy)
    left_gains = per_ear["left"]
    right_gains = per_ear["right"]

    max_positive_gain = max(
        (gain for gains in per_ear.values() for gain in gains.values() if gain > 0.0),
        default=0.0,
    )
    preamp_db = -round(max_positive_gain, 1) if max_positive_gain > 0.0 else 0.0

    lines = [
        "# SpeechClarity Equalizer APO Preset",
        f"# Headphones: {profile.headphones_model}",
        f"# Timestamp: {profile.timestamp.isoformat()}",
        f"# Ear Mode: {profile.settings.ear_mode}",
        f"# Confidence: {profile.metrics.confidence_score:.2f}",
        f"Preamp: {preamp_db:.1f} dB",
    ]

    if left_gains == right_gains:
        shared_lines = _collect_filter_lines(
            left_gains, q=q, include_zero_gains=include_zero_gains
        )
        if shared_lines:
            lines.extend(shared_lines)
        else:
            lines.append("# No boost required (flat 0.0 dB profile)")
    else:
        for channel_label, gains in (("L", left_gains), ("R", right_gains)):
            lines.append(f"Channel: {channel_label}")
            ear_lines = _collect_filter_lines(
                gains, q=q, include_zero_gains=include_zero_gains
            )
            if ear_lines:
                lines.extend(ear_lines)
            else:
                lines.append("# No boost required for this channel")

    return "\n".join(lines) + "\n"


def export_equalizer_apo(
    profile: HearingProfile,
    output_dir: Path | str = RESULTS_DIR,
    *,
    filename: str | None = None,
    q: float = DEFAULT_APO_Q,
    include_zero_gains: bool = False,
    strategy: GainAggregation = "mean",
) -> Path:
    """Write Equalizer APO preset to output_dir and return the created file path."""
    target_name = filename or default_eq_apo_filename(profile)
    content = render_equalizer_apo(
        profile,
        q=q,
        include_zero_gains=include_zero_gains,
        strategy=strategy,
    )
    return write_export_file(content, output_dir, target_name)
