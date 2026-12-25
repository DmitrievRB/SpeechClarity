"""Table-driven tests for JSON and CSV HearingProfile exporters."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from speechclarity.domain.models import HearingProfile
from speechclarity.export import (
    CSV_FIELDNAMES,
    export_profile_csv,
    export_profile_json,
    load_profile_json,
    render_profile_csv,
    render_profile_json,
)

from .helpers import load_fixture_profiles

PROFILES = load_fixture_profiles()


@pytest.mark.parametrize(
    ("case_id", "profile", "expected_filename", "expected_bands"),
    [
        ("normal_hearing", PROFILES[0], "hearing_profile_2026-12-24.json", 6),
        ("left_4khz_dip", PROFILES[1], "hearing_profile_2026-12-24.json", 4),
        ("separate_voices", PROFILES[2], "hearing_profile_2026-12-24.json", 12),
        ("special_headphones", PROFILES[3], "hearing_profile_2026-12-25.json", 4),
        ("empty_bands", PROFILES[4], "hearing_profile_2026-12-26.json", 0),
    ],
)
def test_json_exporter_roundtrip_and_filename(
    tmp_path: Path,
    case_id: str,
    profile: HearingProfile,
    expected_filename: str,
    expected_bands: int,
) -> None:
    rendered = render_profile_json(profile)
    assert rendered.endswith("\n"), case_id
    parsed_raw = json.loads(rendered)
    assert parsed_raw["schema_version"] == "1.0"
    assert len(parsed_raw["bands"]) == expected_bands

    out_path = export_profile_json(profile, tmp_path)
    assert out_path.name == expected_filename, case_id
    assert out_path.exists()

    reloaded = load_profile_json(out_path)
    assert reloaded == profile, case_id


@pytest.mark.parametrize(
    ("case_id", "profile", "expected_filename", "expected_rows"),
    [
        ("normal_hearing", PROFILES[0], "hearing_profile_2026-12-24.csv", 6),
        ("left_4khz_dip", PROFILES[1], "hearing_profile_2026-12-24.csv", 4),
        ("separate_voices", PROFILES[2], "hearing_profile_2026-12-24.csv", 12),
        ("special_headphones_comma", PROFILES[3], "hearing_profile_2026-12-25.csv", 4),
        ("empty_bands", PROFILES[4], "hearing_profile_2026-12-26.csv", 0),
    ],
)
def test_csv_exporter_structure_and_escaping(
    tmp_path: Path,
    case_id: str,
    profile: HearingProfile,
    expected_filename: str,
    expected_rows: int,
) -> None:
    csv_text = render_profile_csv(profile)
    reader = csv.DictReader(io.StringIO(csv_text))
    assert tuple(reader.fieldnames or ()) == CSV_FIELDNAMES, case_id

    rows = list(reader)
    assert len(rows) == expected_rows, case_id

    if rows:
        # Verify RFC-4180 quoting preserves commas in headphones_model
        assert all(r["headphones_model"] == profile.headphones_model for r in rows), case_id
        # Verify deterministic sort by (ear, band_hz, voice_gender)
        sort_keys = [(r["ear"], int(r["band_hz"]), r["voice_gender"]) for r in rows]
        assert sort_keys == sorted(sort_keys), case_id

    out_path = export_profile_csv(profile, tmp_path)
    assert out_path.name == expected_filename, case_id
    assert out_path.read_text(encoding="utf-8") == csv_text


def test_exporter_custom_filename_override(tmp_path: Path) -> None:
    profile = PROFILES[1]
    json_path = export_profile_json(profile, tmp_path / "nested", filename="custom.json")
    csv_path = export_profile_csv(profile, tmp_path / "nested", filename="custom.csv")
    assert json_path == tmp_path / "nested" / "custom.json"
    assert csv_path == tmp_path / "nested" / "custom.csv"
    assert json_path.exists() and csv_path.exists()
