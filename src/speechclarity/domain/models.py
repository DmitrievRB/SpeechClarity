"""Pydantic v2 contracts for dataset manifests, sessions, and hearing profiles."""

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from speechclarity.config import DEFAULT_BANDS_HZ, DEFAULT_HEADPHONES_MODEL, RESULTS_DIR

VoiceGender = Literal["male", "female"]
EarChannel = Literal["left", "right", "binaural"]
EarMode = Literal["separate", "binaural"]
StimulusType = Literal["digit", "minimal_pair", "logatome", "preview"]
AXAnswer = Literal["same", "different", "unheard"]


class Stimulus(BaseModel):
    id: str
    file: str
    text: str
    voice_gender: VoiceGender
    freq_band_hz: int | None = None
    pair_group: str | None = None
    test_type: StimulusType
    lufs: float | None = None
    duration_sec: float | None = None


class Manifest(BaseModel):
    schema_version: str = "1.0"
    sample_rate_hz: int = 48000
    target_lufs: float = -16.0
    stimuli: list[Stimulus]

    def by_id(self, stimulus_id: str) -> Stimulus:
        for stimulus in self.stimuli:
            if stimulus.id == stimulus_id:
                return stimulus
        raise KeyError(f"Stimulus not found: {stimulus_id}")

    def by_type(self, test_type: StimulusType) -> list[Stimulus]:
        return [s for s in self.stimuli if s.test_type == test_type]

    def by_band(self, band_hz: int, voice_gender: VoiceGender | None = None) -> list[Stimulus]:
        return [
            s
            for s in self.stimuli
            if s.freq_band_hz == band_hz
            and (voice_gender is None or s.voice_gender == voice_gender)
        ]


class SessionSettings(BaseModel):
    telephone_filter_300_3400hz: bool = False
    ear_mode: EarMode = "separate"
    separate_voice_staircases: bool = False
    bands_hz: list[int] = Field(default_factory=lambda: list(DEFAULT_BANDS_HZ))
    pink_noise_snr_db: float = 6.0
    headphones_model: str = DEFAULT_HEADPHONES_MODEL


class DINTrial(BaseModel):
    trial_index: int
    ear: EarChannel
    target_digits: str
    user_response: str
    snr_db: float
    is_correct: bool


class AXTrial(BaseModel):
    trial_index: int
    ear: EarChannel
    band_hz: int
    voice_gender: VoiceGender
    stimulus_a_id: str
    stimulus_b_id: str
    is_same_pair: bool
    user_answer: AXAnswer
    is_correct: bool
    gain_db: float
    replays_used: int = Field(default=0, ge=0)


class VolumeTrial(BaseModel):
    trial_index: int
    ear: EarChannel = "binaural"
    target_text: str
    choices: list[str] = Field(default_factory=list)
    user_response: str
    volume_percent: float = Field(ge=0.0, le=100.0)
    volume_db: float | None = None
    is_correct: bool


class ProfileExportSettings(BaseModel):
    telephone_filter_300_3400hz: bool
    ear_mode: EarMode


class ProfileMetrics(BaseModel):
    din_srt_db_snr: float | None = None
    confidence_score: float = Field(ge=0.0, le=1.0)
    false_alarm_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    initial_system_volume_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    speech_threshold_volume_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    speech_threshold_db: float | None = None
    test_volume_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    test_volume_db: float | None = None


class BandResult(BaseModel):
    band_hz: int = Field(gt=0)
    ear: Literal["left", "right"]
    voice_gender: Literal["male", "female", "combined"]
    threshold_db: float
    recommended_gain_db: float


class HearingProfile(BaseModel):
    schema_version: str = "1.0"
    timestamp: datetime
    headphones_model: str
    settings: ProfileExportSettings
    metrics: ProfileMetrics
    bands: list[BandResult]


ACTIVE_ENHANCER_FILENAME = "active_enhancer.json"
DEFAULT_ENHANCER_BANDS: tuple[int, ...] = tuple(DEFAULT_BANDS_HZ)
EarSide = Literal["left", "right"]
ScenarioMode = Literal["normal", "calls", "movies", "music"]


def _default_eq_map() -> dict[int, float]:
    return {band: 0.0 for band in DEFAULT_ENHANCER_BANDS}


def _validate_eq_gains(gains: dict[int, float]) -> dict[int, float]:
    normalized = _default_eq_map()
    for raw_band, raw_gain in gains.items():
        band = int(raw_band)
        if band not in DEFAULT_ENHANCER_BANDS:
            raise ValueError(
                f"Unsupported EQ band {band} Hz; expected one of {DEFAULT_ENHANCER_BANDS}"
            )
        gain = float(raw_gain)
        if not math.isfinite(gain) or not (-12.0 <= gain <= 12.0):
            raise ValueError(f"EQ gain for {band} Hz must be in [-12.0, +12.0], got {gain}")
        normalized[band] = round(gain, 2)
    return normalized


class SoundEnhancerSettings(BaseModel):
    """FXSound-style live/preview sound enhancer settings (persisted as JSON)."""

    enabled: bool = False
    eq_left_db: dict[int, float] = Field(default_factory=_default_eq_map)
    eq_right_db: dict[int, float] = Field(default_factory=_default_eq_map)
    clarity: float = Field(default=0.0, ge=0.0, le=10.0)
    dynamic_boost: float = Field(default=0.0, ge=0.0, le=10.0)
    volume_db: float = Field(default=0.0, ge=-18.0, le=12.0)
    headphones_model: str = DEFAULT_HEADPHONES_MODEL
    output_device_name: str | None = None
    output_hostapi: str | None = None
    onboarding_completed: bool = False
    correction_strength_pct: int = Field(default=100, ge=0, le=150)
    scenario: ScenarioMode = "normal"
    preset_id: str | None = None
    rnnoise_enabled: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Optional raw measurements from the 4-step testing wizard (Stage 8).
    measured_eq_db: dict[EarSide, dict[int, float]] | None = None
    measured_clarity: float | None = Field(default=None, ge=0.0, le=10.0)
    measured_dynamic_boost: float | None = Field(default=None, ge=0.0, le=10.0)
    measured_volume_db: float | None = Field(default=None, ge=-18.0, le=12.0)

    @field_validator("eq_left_db", "eq_right_db")
    @classmethod
    def _check_eq_map(cls, value: dict[int, float]) -> dict[int, float]:
        return _validate_eq_gains(value)

    @field_validator("measured_eq_db")
    @classmethod
    def _check_measured_eq(
        cls, value: dict[EarSide, dict[int, float]] | None
    ) -> dict[EarSide, dict[int, float]] | None:
        if value is None:
            return None
        return {ear: _validate_eq_gains(gains) for ear, gains in value.items()}

    @classmethod
    def from_hearing_profile(
        cls,
        profile: HearingProfile,
        *,
        enabled: bool = True,
    ) -> "SoundEnhancerSettings":
        """Build SoundEnhancerSettings from a measured HearingProfile (clamped to ±12 dB)."""
        grouped: dict[EarSide, dict[int, list[float]]] = {"left": {}, "right": {}}
        for band in profile.bands:
            if band.band_hz in DEFAULT_ENHANCER_BANDS:
                grouped[band.ear].setdefault(band.band_hz, []).append(
                    float(band.recommended_gain_db)
                )

        def _ear_map(side: EarSide) -> dict[int, float]:
            gains = _default_eq_map()
            for freq_hz, values in grouped[side].items():
                mean_gain = sum(values) / len(values)
                gains[freq_hz] = round(max(-12.0, min(12.0, mean_gain)), 1)
            return gains

        left = _ear_map("left")
        right = _ear_map("right")
        return cls(
            enabled=enabled,
            eq_left_db=left,
            eq_right_db=right,
            headphones_model=profile.headphones_model,
            timestamp=profile.timestamp,
            measured_eq_db={"left": dict(left), "right": dict(right)},
        )

    def save_json(self, path: Path | str | None = None) -> Path:
        """Persist settings as UTF-8 JSON (default: results/active_enhancer.json)."""
        target = Path(path) if path is not None else RESULTS_DIR / ACTIVE_ENHANCER_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: Path | str | None = None) -> "SoundEnhancerSettings":
        """Load settings from UTF-8 JSON (default: results/active_enhancer.json)."""
        target = Path(path) if path is not None else RESULTS_DIR / ACTIVE_ENHANCER_FILENAME
        return cls.model_validate_json(target.read_text(encoding="utf-8"))
