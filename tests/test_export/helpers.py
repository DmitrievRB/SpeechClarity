"""Shared fixture loader for export tests."""

from __future__ import annotations

from pathlib import Path

from pydantic import TypeAdapter

from speechclarity.domain.models import HearingProfile

_FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "profiles.json"
_ADAPTER = TypeAdapter(list[HearingProfile])


def load_fixture_profiles() -> list[HearingProfile]:
    """Load and validate all HearingProfile fixtures from JSON."""
    return _ADAPTER.validate_json(_FIXTURES_PATH.read_text(encoding="utf-8"))
