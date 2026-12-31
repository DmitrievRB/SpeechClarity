"""Unit tests for SpeechClarity domain contracts."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from speechclarity.config import DEFAULT_BANDS_HZ
from speechclarity.domain.models import (
    AXTrial,
    BandResult,
    HearingProfile,
    Manifest,
    ProfileExportSettings,
    ProfileMetrics,
    SoundEnhancerSettings,
    Stimulus,
)


def test_stimulus_round_trip_matches_spec() -> None:
    raw = {
        "id": "female_sapa_01",
        "file": "female/sapa.wav",
        "text": "сапа",
        "voice_gender": "female",
        "freq_band_hz": 4000,
        "pair_group": "sibilants_4k",
        "test_type": "logatome",
    }
    stimulus = Stimulus.model_validate(raw)
    dumped = stimulus.model_dump(mode="json")
    assert Stimulus.model_validate(dumped) == stimulus
    assert stimulus.id == "female_sapa_01"
    assert stimulus.freq_band_hz == 4000
    assert stimulus.test_type == "logatome"


def test_hearing_profile_round_trip_matches_spec() -> None:
    raw = {
        "schema_version": "1.0",
        "timestamp": "2026-12-24T10:00:00Z",
        "headphones_model": "Walker WBT-83",
        "settings": {
            "telephone_filter_300_3400hz": True,
            "ear_mode": "separate",
        },
        "metrics": {
            "din_srt_db_snr": -4.5,
            "confidence_score": 0.92,
        },
        "bands": [
            {
                "band_hz": 500,
                "ear": "left",
                "voice_gender": "female",
                "threshold_db": 0.0,
                "recommended_gain_db": 0.0,
            },
            {
                "band_hz": 4000,
                "ear": "left",
                "voice_gender": "female",
                "threshold_db": 18.0,
                "recommended_gain_db": 6.5,
            },
        ],
    }
    profile = HearingProfile.model_validate(raw)
    json_str = profile.model_dump_json()
    restored = HearingProfile.model_validate_json(json_str)
    assert restored == profile
    assert restored.headphones_model == "Walker WBT-83"
    assert restored.metrics.din_srt_db_snr == -4.5
    assert restored.metrics.confidence_score == 0.92
    assert len(restored.bands) == 2


@pytest.mark.parametrize("bad_score", [-0.1, 1.5])
def test_profile_metrics_rejects_invalid_confidence_score(bad_score: float) -> None:
    with pytest.raises(ValidationError):
        ProfileMetrics(confidence_score=bad_score)


def test_stimulus_rejects_invalid_voice_gender() -> None:
    with pytest.raises(ValidationError):
        Stimulus(
            id="x",
            file="x.wav",
            text="тест",
            voice_gender="robot",  # type: ignore[arg-type]
            test_type="logatome",
        )


@pytest.mark.parametrize("bad_band", [0, -500])
def test_band_result_rejects_non_positive_band(bad_band: int) -> None:
    with pytest.raises(ValidationError):
        BandResult(
            band_hz=bad_band,
            ear="left",
            voice_gender="combined",
            threshold_db=5.0,
            recommended_gain_db=2.0,
        )


def test_ax_trial_rejects_negative_replays() -> None:
    with pytest.raises(ValidationError):
        AXTrial(
            trial_index=0,
            ear="left",
            band_hz=4000,
            voice_gender="female",
            stimulus_a_id="a",
            stimulus_b_id="b",
            is_same_pair=False,
            user_answer="different",
            is_correct=True,
            gain_db=4.0,
            replays_used=-1,
        )


def test_manifest_lookup_methods() -> None:
    stimuli = [
        Stimulus(
            id="female_sapa_01",
            file="female/sapa.wav",
            text="сапа",
            voice_gender="female",
            freq_band_hz=4000,
            pair_group="sibilants_4k",
            test_type="logatome",
        ),
        Stimulus(
            id="male_sapa_01",
            file="male/sapa.wav",
            text="сапа",
            voice_gender="male",
            freq_band_hz=4000,
            pair_group="sibilants_4k",
            test_type="logatome",
        ),
        Stimulus(
            id="female_digit_3",
            file="female/digit_3.wav",
            text="три",
            voice_gender="female",
            test_type="digit",
        ),
    ]
    manifest = Manifest(stimuli=stimuli)

    assert manifest.by_id("female_sapa_01").text == "сапа"
    with pytest.raises(KeyError):
        manifest.by_id("missing_id")

    assert [s.id for s in manifest.by_type("digit")] == ["female_digit_3"]
    assert len(manifest.by_type("logatome")) == 2

    assert len(manifest.by_band(4000)) == 2
    assert [s.id for s in manifest.by_band(4000, voice_gender="male")] == ["male_sapa_01"]
    assert manifest.by_band(1000) == []


def test_sound_enhancer_settings_defaults_and_json_persistence(tmp_path: Path) -> None:
    settings = SoundEnhancerSettings()
    assert settings.enabled is False
    assert tuple(settings.eq_left_db.keys()) == tuple(DEFAULT_BANDS_HZ)
    assert tuple(settings.eq_right_db.keys()) == tuple(DEFAULT_BANDS_HZ)
    assert all(v == 0.0 for v in settings.eq_left_db.values())
    assert settings.clarity == 0.0
    assert settings.dynamic_boost == 0.0
    assert settings.volume_db == 0.0
    assert settings.measured_eq_db is None
    assert settings.measured_clarity is None
    assert settings.measured_dynamic_boost is None
    assert settings.measured_volume_db is None
    assert settings.output_device_name is None
    assert settings.output_hostapi is None

    custom = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={4000: 6.5, 6000: 4.0},
        eq_right_db={3000: -2.5},
        clarity=5.5,
        dynamic_boost=4.0,
        volume_db=-3.0,
        headphones_model="Sony WH-1000XM5",
        output_device_name="Динамики (Sony WH-1000XM5)",
        output_hostapi="Windows WASAPI",
        measured_clarity=5.0,
        measured_dynamic_boost=3.5,
        measured_volume_db=-2.0,
    )
    out_path = tmp_path / "active_enhancer.json"
    saved = custom.save_json(out_path)
    assert saved == out_path
    loaded = SoundEnhancerSettings.load_json(out_path)
    assert loaded == custom
    assert loaded.eq_left_db[500] == 0.0
    assert loaded.eq_left_db[4000] == 6.5
    assert loaded.eq_right_db[3000] == -2.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eq_left_db": {4000: 12.5}},
        {"eq_right_db": {500: -12.5}},
        {"eq_left_db": {12000: 2.0}},
        {"clarity": -0.1},
        {"clarity": 10.5},
        {"dynamic_boost": -1.0},
        {"dynamic_boost": 11.0},
        {"volume_db": -18.5},
        {"volume_db": 12.5},
    ],
)
def test_sound_enhancer_settings_rejects_out_of_range_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SoundEnhancerSettings(**kwargs)  # type: ignore[arg-type]


def test_sound_enhancer_settings_from_hearing_profile_clamps_and_averages() -> None:
    profile = HearingProfile(
        timestamp=datetime(2026, 12, 24, 15, 0, tzinfo=UTC),
        headphones_model="Walker WBT-83",
        settings=ProfileExportSettings(telephone_filter_300_3400hz=False, ear_mode="separate"),
        metrics=ProfileMetrics(confidence_score=0.95),
        bands=[
            BandResult(
                band_hz=4000,
                ear="left",
                voice_gender="female",
                threshold_db=20.0,
                recommended_gain_db=4.0,
            ),
            BandResult(
                band_hz=4000,
                ear="left",
                voice_gender="male",
                threshold_db=24.0,
                recommended_gain_db=8.0,
            ),
            BandResult(
                band_hz=6000,
                ear="right",
                voice_gender="combined",
                threshold_db=35.0,
                recommended_gain_db=16.5,
            ),
            BandResult(
                band_hz=500,
                ear="right",
                voice_gender="combined",
                threshold_db=-10.0,
                recommended_gain_db=-15.0,
            ),
        ],
    )
    settings = SoundEnhancerSettings.from_hearing_profile(profile)
    assert settings.enabled is True
    assert settings.headphones_model == "Walker WBT-83"
    assert settings.timestamp == profile.timestamp
    assert settings.eq_left_db[4000] == pytest.approx(6.0)
    assert settings.eq_right_db[6000] == pytest.approx(12.0)
    assert settings.eq_right_db[500] == pytest.approx(-12.0)
    assert settings.eq_left_db[500] == 0.0
    assert settings.measured_eq_db is not None
    assert settings.measured_eq_db["left"][4000] == pytest.approx(6.0)
    assert 8000 in settings.eq_left_db and settings.eq_left_db[8000] == 0.0


def test_sound_enhancer_settings_migrates_legacy_6_band_json(tmp_path: Path) -> None:
    legacy_json = """
    {
      "enabled": true,
      "eq_left_db": {"500": -1.0, "1000": 0.0, "2000": 2.0, "3000": 3.0, "4000": 5.0, "6000": 6.0},
      "eq_right_db": {"500": 0.0, "1000": 0.5, "2000": 1.0, "3000": 2.0, "4000": 3.0, "6000": 4.0},
      "clarity": 4.0,
      "dynamic_boost": 3.0,
      "volume_db": -1.0,
      "measured_eq_db": {
        "left": {"500": -1.0, "1000": 0.0, "2000": 2.0, "3000": 3.0, "4000": 5.0, "6000": 6.0},
        "right": {"500": 0.0, "1000": 0.5, "2000": 1.0, "3000": 2.0, "4000": 3.0, "6000": 4.0}
      }
    }
    """
    path = tmp_path / "legacy_active_enhancer.json"
    path.write_text(legacy_json, encoding="utf-8")
    loaded = SoundEnhancerSettings.load_json(path)
    assert tuple(loaded.eq_left_db.keys()) == tuple(DEFAULT_BANDS_HZ)
    assert loaded.eq_left_db[6000] == pytest.approx(6.0)
    assert loaded.eq_left_db[8000] == pytest.approx(0.0)
    assert loaded.eq_right_db[8000] == pytest.approx(0.0)
    assert loaded.measured_eq_db is not None
    assert loaded.measured_eq_db["left"][8000] == pytest.approx(0.0)
    assert loaded.measured_eq_db["right"][6000] == pytest.approx(4.0)
