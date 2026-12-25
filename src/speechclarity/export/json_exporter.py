"""JSON exporter for HearingProfile contract (hearing_profile_<date>.json)."""

from __future__ import annotations

from pathlib import Path

from speechclarity.config import RESULTS_DIR
from speechclarity.domain.models import HearingProfile
from speechclarity.export.common import format_profile_date, write_export_file


def default_json_filename(profile: HearingProfile) -> str:
    """Return canonical filename hearing_profile_<date>.json."""
    return f"hearing_profile_{format_profile_date(profile)}.json"


def render_profile_json(profile: HearingProfile, *, indent: int = 2) -> str:
    """Serialize HearingProfile to pretty-printed JSON with trailing newline."""
    return profile.model_dump_json(indent=indent) + "\n"


def export_profile_json(
    profile: HearingProfile,
    output_dir: Path | str = RESULTS_DIR,
    *,
    filename: str | None = None,
    indent: int = 2,
) -> Path:
    """Write HearingProfile JSON to output_dir and return the created file path."""
    target_name = filename or default_json_filename(profile)
    return write_export_file(render_profile_json(profile, indent=indent), output_dir, target_name)


def load_profile_json(path: Path | str) -> HearingProfile:
    """Load and validate a HearingProfile from a JSON file."""
    return HearingProfile.model_validate_json(Path(path).read_text(encoding="utf-8"))
