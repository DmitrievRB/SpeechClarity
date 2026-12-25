"""CSV exporter for HearingProfile (hearing_profile_<date>.csv)."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from speechclarity.config import RESULTS_DIR
from speechclarity.domain.models import HearingProfile
from speechclarity.export.common import format_profile_date, write_export_file

CSV_FIELDNAMES = (
    "timestamp",
    "headphones_model",
    "ear_mode",
    "telephone_filter_300_3400hz",
    "din_srt_db_snr",
    "confidence_score",
    "false_alarm_rate",
    "ear",
    "band_hz",
    "voice_gender",
    "threshold_db",
    "recommended_gain_db",
)


def default_csv_filename(profile: HearingProfile) -> str:
    """Return canonical filename hearing_profile_<date>.csv."""
    return f"hearing_profile_{format_profile_date(profile)}.csv"


def render_profile_csv(profile: HearingProfile) -> str:
    """Render HearingProfile bands and session metadata as RFC-4180 CSV."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDNAMES, lineterminator="\n")
    writer.writeheader()

    sorted_bands = sorted(profile.bands, key=lambda b: (b.ear, b.band_hz, b.voice_gender))
    timestamp_iso = profile.timestamp.isoformat()
    for band in sorted_bands:
        writer.writerow(
            {
                "timestamp": timestamp_iso,
                "headphones_model": profile.headphones_model,
                "ear_mode": profile.settings.ear_mode,
                "telephone_filter_300_3400hz": profile.settings.telephone_filter_300_3400hz,
                "din_srt_db_snr": profile.metrics.din_srt_db_snr,
                "confidence_score": profile.metrics.confidence_score,
                "false_alarm_rate": profile.metrics.false_alarm_rate,
                "ear": band.ear,
                "band_hz": band.band_hz,
                "voice_gender": band.voice_gender,
                "threshold_db": band.threshold_db,
                "recommended_gain_db": band.recommended_gain_db,
            }
        )
    return buffer.getvalue()


def export_profile_csv(
    profile: HearingProfile,
    output_dir: Path | str = RESULTS_DIR,
    *,
    filename: str | None = None,
) -> Path:
    """Write HearingProfile CSV to output_dir and return the created file path."""
    target_name = filename or default_csv_filename(profile)
    return write_export_file(render_profile_csv(profile), output_dir, target_name)
