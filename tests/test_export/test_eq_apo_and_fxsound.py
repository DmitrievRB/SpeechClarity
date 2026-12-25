"""Table-driven tests for Equalizer APO and FXSound exporters."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from speechclarity.domain.models import HearingProfile
from speechclarity.export import (
    FXSoundRow,
    build_fxsound_table,
    export_equalizer_apo,
    export_fxsound_table,
    render_equalizer_apo,
    render_fxsound_table,
)

from .helpers import load_fixture_profiles

PROFILES = load_fixture_profiles()
_FILTER_LINE_RE = re.compile(
    r"^Filter: ON PK Fc (\d+) Hz Gain (-?\d+\.\d) dB Q (\d+\.\d{3})$"
)


@pytest.mark.parametrize(
    (
        "case_id",
        "profile",
        "expected_filename",
        "expected_preamp",
        "expect_channel_split",
        "expected_filter_count",
    ),
    [
        ("normal_flat", PROFILES[0], "equalizer_apo_Walker_WBT-83.txt", "Preamp: 0.0 dB", False, 0),
        (
            "left_4khz_dip",
            PROFILES[1],
            "equalizer_apo_Walker_WBT-83.txt",
            "Preamp: -6.2 dB",
            True,
            1,
        ),
        (
            "separate_voices",
            PROFILES[2],
            "equalizer_apo_Sennheiser_HD_560S.txt",
            "Preamp: -7.0 dB",
            True,
            4,
        ),
        (
            "special_headphones_high_gain",
            PROFILES[3],
            "equalizer_apo_Sony_WH-1000XM5_USB-C_2026.txt",
            "Preamp: -12.0 dB",
            False,
            1,
        ),
        (
            "empty_bands_fallback_name",
            PROFILES[4],
            "equalizer_apo_headphones.txt",
            "Preamp: 0.0 dB",
            False,
            0,
        ),
    ],
)
def test_eq_apo_exporter_parametrized(
    tmp_path: Path,
    case_id: str,
    profile: HearingProfile,
    expected_filename: str,
    expected_preamp: str,
    expect_channel_split: bool,
    expected_filter_count: int,
) -> None:
    content = render_equalizer_apo(profile)
    lines = content.splitlines()
    assert expected_preamp in lines, case_id
    assert "-0.0 dB" not in content, case_id

    has_channels = ("Channel: L" in lines) and ("Channel: R" in lines)
    assert has_channels is expect_channel_split, case_id

    filter_lines = [line for line in lines if line.startswith("Filter:")]
    assert len(filter_lines) == expected_filter_count, case_id
    for fline in filter_lines:
        assert _FILTER_LINE_RE.match(fline), f"{case_id}: bad filter syntax: {fline}"

    out_path = export_equalizer_apo(profile, tmp_path)
    assert out_path.name == expected_filename, case_id
    assert out_path.exists()


def test_eq_apo_include_zero_gains_and_max_strategy() -> None:
    # PROFILES[2] has 4000 Hz left: male=6.0, female=8.0 -> mean=7.0, max=8.0
    content_max = render_equalizer_apo(
        PROFILES[2], include_zero_gains=True, strategy="max", q=2.0
    )
    assert "Preamp: -8.0 dB" in content_max
    assert "Filter: ON PK Fc 500 Hz Gain 0.0 dB Q 2.000" in content_max
    assert "Filter: ON PK Fc 4000 Hz Gain 8.0 dB Q 2.000" in content_max


def test_eq_apo_invalid_q_raises() -> None:
    with pytest.raises(ValueError, match="Q factor must be positive"):
        render_equalizer_apo(PROFILES[0], q=0.0)


@pytest.mark.parametrize(
    ("case_id", "profile", "expected_rows"),
    [
        (
            "normal_flat",
            PROFILES[0],
            [
                FXSoundRow(500, 0.0, 0.0, 0.0),
                FXSoundRow(1000, 0.0, 0.0, 0.0),
                FXSoundRow(4000, 0.0, 0.0, 0.0),
            ],
        ),
        (
            "left_4khz_dip",
            PROFILES[1],
            [
                FXSoundRow(500, 0.0, 0.0, 0.0),
                FXSoundRow(4000, 3.1, 6.2, 0.0),
            ],
        ),
        (
            "separate_voices_mean",
            PROFILES[2],
            [
                FXSoundRow(500, 0.0, 0.0, 0.0),
                FXSoundRow(2000, 2.2, 4.0, 0.4),
                FXSoundRow(4000, 6.0, 7.0, 5.0),
            ],
        ),
        ("empty_bands", PROFILES[4], []),
    ],
)
def test_fxsound_table_parametrized(
    tmp_path: Path,
    case_id: str,
    profile: HearingProfile,
    expected_rows: list[FXSoundRow],
) -> None:
    rows = build_fxsound_table(profile)
    assert rows == expected_rows, case_id

    text = render_fxsound_table(profile)
    if expected_rows:
        for row in expected_rows:
            assert f"{row.freq_hz}" in text
            assert "Hz ->" in text
    else:
        assert "no frequency bands recorded" in text

    out_path = export_fxsound_table(profile, tmp_path)
    assert out_path.exists()
    assert out_path.read_text(encoding="utf-8") == text
