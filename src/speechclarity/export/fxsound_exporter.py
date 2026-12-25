"""FXSound Hz -> dB lookup table exporter for manual transfer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from speechclarity.config import RESULTS_DIR
from speechclarity.domain.models import HearingProfile
from speechclarity.export.common import (
    GainAggregation,
    aggregate_combined_band_gains,
    aggregate_ear_band_gains,
    sanitize_filename_part,
    write_export_file,
)


@dataclass(frozen=True, slots=True)
class FXSoundRow:
    """Single frequency band entry in the FXSound Hz -> dB table."""

    freq_hz: int
    gain_db: float
    left_gain_db: float | None = None
    right_gain_db: float | None = None


def default_fxsound_filename(profile: HearingProfile) -> str:
    """Return default filename fxsound_<headphones>.txt."""
    token = sanitize_filename_part(profile.headphones_model, fallback="headphones")
    return f"fxsound_{token}.txt"


def build_fxsound_table(
    profile: HearingProfile,
    *,
    strategy: GainAggregation = "mean",
) -> list[FXSoundRow]:
    """Build sorted (Hz -> dB) rows for FXSound EQ transfer."""
    combined = aggregate_combined_band_gains(profile, strategy=strategy)
    per_ear = aggregate_ear_band_gains(profile, strategy=strategy)
    left = per_ear["left"]
    right = per_ear["right"]

    return [
        FXSoundRow(
            freq_hz=freq_hz,
            gain_db=gain_db,
            left_gain_db=left.get(freq_hz),
            right_gain_db=right.get(freq_hz),
        )
        for freq_hz, gain_db in sorted(combined.items())
    ]


def _format_db(value: float | None) -> str:
    if value is None:
        return "-"
    clean = 0.0 if abs(value) < 1e-6 else value
    return f"{clean:+.1f} dB" if clean != 0.0 else "0.0 dB"


def render_fxsound_table(
    profile: HearingProfile,
    *,
    strategy: GainAggregation = "mean",
) -> str:
    """Render human-readable Hz -> dB table for FXSound."""
    rows = build_fxsound_table(profile, strategy=strategy)
    lines = [
        f"FXSound EQ Table — {profile.headphones_model}",
        f"Timestamp: {profile.timestamp.isoformat()}",
        f"Aggregation: {strategy} | Confidence: {profile.metrics.confidence_score:.2f}",
        "",
        "Hz -> dB (Left / Right):",
    ]
    if not rows:
        lines.append("(no frequency bands recorded)")
    else:
        for row in rows:
            lines.append(
                f"{row.freq_hz:>5} Hz -> {_format_db(row.gain_db):>8} "
                f"(L: {_format_db(row.left_gain_db):>8}, R: {_format_db(row.right_gain_db):>8})"
            )
    return "\n".join(lines) + "\n"


def export_fxsound_table(
    profile: HearingProfile,
    output_dir: Path | str = RESULTS_DIR,
    *,
    filename: str | None = None,
    strategy: GainAggregation = "mean",
) -> Path:
    """Write FXSound Hz -> dB text table to output_dir and return its path."""
    target_name = filename or default_fxsound_filename(profile)
    content = render_fxsound_table(profile, strategy=strategy)
    return write_export_file(content, output_dir, target_name)
