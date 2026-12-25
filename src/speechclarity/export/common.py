"""Shared helpers for SpeechClarity exporters."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from speechclarity.domain.models import HearingProfile

EarSide = Literal["left", "right"]
GainAggregation = Literal["mean", "max"]

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def format_profile_date(profile: HearingProfile) -> str:
    """Return YYYY-MM-DD date string from profile timestamp."""
    return profile.timestamp.strftime("%Y-%m-%d")


def sanitize_filename_part(value: str, fallback: str = "headphones") -> str:
    """Sanitize a free-form string (e.g. headphones model) into a safe filename token."""
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or fallback


def write_export_file(content: str, output_dir: Path | str, filename: str) -> Path:
    """Ensure output_dir exists and write UTF-8 text to output_dir / filename."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    target_path.write_text(content, encoding="utf-8")
    return target_path


def _reduce_gains(values: list[float], strategy: GainAggregation) -> float:
    if strategy == "mean":
        return round(sum(values) / len(values), 1)
    if strategy == "max":
        return round(max(values), 1)
    raise ValueError(f"Unsupported aggregation strategy: {strategy}")


def aggregate_ear_band_gains(
    profile: HearingProfile,
    *,
    strategy: GainAggregation = "mean",
) -> dict[EarSide, dict[int, float]]:
    """Aggregate recommended gains per (ear, band_hz) across voice genders."""
    grouped: dict[EarSide, dict[int, list[float]]] = {"left": {}, "right": {}}
    for band in profile.bands:
        grouped[band.ear].setdefault(band.band_hz, []).append(float(band.recommended_gain_db))

    return {
        ear: {
            freq_hz: _reduce_gains(gains, strategy)
            for freq_hz, gains in sorted(bands.items())
        }
        for ear, bands in grouped.items()
    }


def aggregate_combined_band_gains(
    profile: HearingProfile,
    *,
    strategy: GainAggregation = "mean",
) -> dict[int, float]:
    """Aggregate recommended gains per band_hz across both ears and voices."""
    grouped: dict[int, list[float]] = {}
    for band in profile.bands:
        grouped.setdefault(band.band_hz, []).append(float(band.recommended_gain_db))
    return {
        freq_hz: _reduce_gains(gains, strategy)
        for freq_hz, gains in sorted(grouped.items())
    }
