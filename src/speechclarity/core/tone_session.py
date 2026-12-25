"""Sequential pure-tone hearing threshold sweep (no UI, no Qt)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import numpy as np

from speechclarity.audio.backend import AudioBackend
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.domain.models import (
    BandResult,
    EarChannel,
    EarMode,
    HearingProfile,
    ProfileExportSettings,
    ProfileMetrics,
)
from speechclarity.dsp.filters import apply_fade, soft_limit
from speechclarity.dsp.mixer import pan_mono_to_stereo

TonePhase = Literal["ascending", "refining"]

# Approximate ISO 226 / ISO 389-8 RETSPL threshold offsets (dB relative to 1000 Hz)
# so normal hearing yields ~0 dB across bands instead of cutting 2-4 kHz.
ISO226_OFFSET_DB: dict[int, float] = {
    500: 4.0,
    1000: 0.0,
    2000: -1.5,
    3000: -4.0,
    4000: -3.5,
    6000: 3.0,
}


@dataclass(frozen=True, slots=True)
class ToneSweepConfig:
    """Configuration for sequential per-ear frequency threshold sweep."""

    bands_hz: tuple[int, ...] = (1000, 2000, 3000, 4000, 6000, 500)
    start_dbfs: float = -48.0
    min_dbfs: float = -60.0
    max_dbfs: float = -2.0
    coarse_step_db: float = 8.0
    fine_down_db: float = 4.0
    fine_up_db: float = 2.0
    max_fine_steps: int = 3
    sample_rate_hz: int = SAMPLE_RATE_HZ
    pulse_duration_sec: float = 0.18
    pulse_gap_sec: float = 0.08
    pulse_count: int = 3
    fade_ms: float = 20.0


@dataclass(frozen=True, slots=True)
class TonePrompt:
    """Single pulsed tone prompt presented to the listener."""

    step_index: int
    total_steps: int
    ear: EarChannel
    band_index_in_ear: int
    bands_per_ear: int
    band_hz: int
    level_dbfs: float
    phase: TonePhase
    audio: np.ndarray
    sample_rate_hz: int
    last_change_note: str = ""


def generate_pulsed_tone(
    freq_hz: int,
    level_dbfs: float,
    *,
    ear: EarChannel,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    pulse_duration_sec: float = 0.18,
    pulse_gap_sec: float = 0.08,
    pulse_count: int = 3,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """Generate a smooth pulsed sine tone panned strictly to the requested ear."""
    pulse_len = max(1, int(round(pulse_duration_sec * sample_rate_hz)))
    gap_len = max(0, int(round(pulse_gap_sec * sample_rate_hz)))
    t = np.arange(pulse_len, dtype=np.float64) / float(sample_rate_hz)
    amp = 10.0 ** (float(level_dbfs) / 20.0)
    pulse = apply_fade(
        amp * np.sin(2.0 * np.pi * float(freq_hz) * t),
        fade_ms=fade_ms,
        sample_rate_hz=sample_rate_hz,
    )
    gap = np.zeros(gap_len, dtype=np.float64)
    chunks: list[np.ndarray] = []
    for idx in range(max(1, pulse_count)):
        if idx > 0 and gap.size > 0:
            chunks.append(gap)
        chunks.append(pulse)
    mono = soft_limit(np.concatenate(chunks), ceiling=1.0)
    return pan_mono_to_stereo(mono, ear=ear)


class ToneSweepSession:
    """Walks through ears and frequencies one by one, updating level on every click."""

    def __init__(
        self,
        *,
        ear_mode: EarMode = "separate",
        config: ToneSweepConfig | None = None,
        audio_backend: AudioBackend | None = None,
    ) -> None:
        self.ear_mode: EarMode = ear_mode
        self.config = config or ToneSweepConfig()
        self.audio_backend = audio_backend
        self.ears: list[EarChannel] = ["left", "right"] if ear_mode == "separate" else ["binaural"]
        self._schedule: list[tuple[EarChannel, int, int]] = [
            (ear, idx, band_hz)
            for ear in self.ears
            for idx, band_hz in enumerate(self.config.bands_hz, start=1)
        ]
        self._cursor = 0
        self._current_level = float(self.config.start_dbfs)
        self._phase: TonePhase = "ascending"
        self._last_heard_dbfs: float | None = None
        self._fine_steps = 0
        self._last_change_note = "Начальный уровень"
        self.thresholds_dbfs: dict[tuple[EarChannel, int], float] = {}
        self._current_prompt: TonePrompt | None = None

    @property
    def total_steps(self) -> int:
        return len(self._schedule)

    @property
    def is_finished(self) -> bool:
        return self._cursor >= len(self._schedule)

    @property
    def current_prompt(self) -> TonePrompt | None:
        return self._current_prompt

    def next_prompt(self) -> TonePrompt:
        """Build or return the active prompt for the current ear/frequency/level."""
        if self._current_prompt is not None:
            return self._current_prompt
        if self.is_finished:
            raise RuntimeError("Tone sweep session is already finished")

        ear, band_index_in_ear, band_hz = self._schedule[self._cursor]
        audio = generate_pulsed_tone(
            band_hz,
            self._current_level,
            ear=ear,
            sample_rate_hz=self.config.sample_rate_hz,
            pulse_duration_sec=self.config.pulse_duration_sec,
            pulse_gap_sec=self.config.pulse_gap_sec,
            pulse_count=self.config.pulse_count,
            fade_ms=self.config.fade_ms,
        )
        self._current_prompt = TonePrompt(
            step_index=self._cursor + 1,
            total_steps=len(self._schedule),
            ear=ear,
            band_index_in_ear=band_index_in_ear,
            bands_per_ear=len(self.config.bands_hz),
            band_hz=band_hz,
            level_dbfs=round(self._current_level, 1),
            phase=self._phase,
            audio=audio,
            sample_rate_hz=self.config.sample_rate_hz,
            last_change_note=self._last_change_note,
        )
        return self._current_prompt

    def play_current(self, *, blocking: bool = False) -> TonePrompt:
        """Ensure active prompt exists and play it via audio_backend."""
        prompt = self.next_prompt()
        if self.audio_backend is not None:
            self.audio_backend.play(
                prompt.audio,
                sample_rate_hz=prompt.sample_rate_hz,
                blocking=blocking,
            )
        return prompt

    def submit_response(self, heard: bool) -> TonePrompt | None:
        """Record 'heard' or 'not heard'; always changes level or advances to next band."""
        if self.is_finished:
            raise RuntimeError("Tone sweep session is already finished")

        cfg = self.config
        ear, _band_idx, band_hz = self._schedule[self._cursor]
        level = self._current_level
        self._current_prompt = None

        if self._phase == "ascending":
            if not heard:
                if level >= cfg.max_dbfs - 1e-6:
                    self._finish_band(ear, band_hz, cfg.max_dbfs, "Зафиксирован максимум")
                else:
                    new_level = min(cfg.max_dbfs, round(level + cfg.coarse_step_db, 1))
                    delta = new_level - level
                    self._current_level = new_level
                    self._last_change_note = f"Громче: +{delta:.0f} дБ"
            else:
                self._last_heard_dbfs = level
                if level <= cfg.min_dbfs + 1e-6:
                    self._finish_band(ear, band_hz, cfg.min_dbfs, "Слышно на минимуме")
                else:
                    self._phase = "refining"
                    self._fine_steps = 0
                    new_level = max(cfg.min_dbfs, round(level - cfg.fine_down_db, 1))
                    delta = level - new_level
                    self._current_level = new_level
                    self._last_change_note = f"Уточнение границы: −{delta:.0f} дБ"
        else:
            self._fine_steps += 1
            if not heard:
                ref_heard = self._last_heard_dbfs if self._last_heard_dbfs is not None else level
                if (
                    self._fine_steps >= cfg.max_fine_steps
                    or level + cfg.fine_up_db >= ref_heard - 1e-6
                ):
                    est = round((level + ref_heard) / 2.0, 1)
                    self._finish_band(ear, band_hz, est, "Граница зафиксирована")
                else:
                    new_level = min(cfg.max_dbfs, round(level + cfg.fine_up_db, 1))
                    delta = new_level - level
                    self._current_level = new_level
                    self._last_change_note = f"Уточнение: +{delta:.0f} дБ"
            else:
                self._last_heard_dbfs = level
                if self._fine_steps >= cfg.max_fine_steps or level <= cfg.min_dbfs + 1e-6:
                    self._finish_band(ear, band_hz, level, "Граница зафиксирована")
                else:
                    new_level = max(cfg.min_dbfs, round(level - cfg.fine_down_db, 1))
                    delta = level - new_level
                    self._current_level = new_level
                    self._last_change_note = f"Уточнение: −{delta:.0f} дБ"

        if self.is_finished:
            return None
        return self.next_prompt()

    def _finish_band(self, ear: EarChannel, band_hz: int, threshold_dbfs: float, note: str) -> None:
        self.thresholds_dbfs[(ear, band_hz)] = round(float(threshold_dbfs), 1)
        self._cursor += 1
        self._current_level = float(self.config.start_dbfs)
        self._phase = "ascending"
        self._last_heard_dbfs = None
        self._fine_steps = 0
        self._last_change_note = f"{note} → следующая частота"

    def progress_fraction(self) -> float:
        if not self._schedule:
            return 1.0
        if self.is_finished:
            return 1.0
        span = max(1.0, self.config.max_dbfs - self.config.start_dbfs)
        if self._phase == "ascending":
            intra = 0.6 * max(0.0, min(1.0, (self._current_level - self.config.start_dbfs) / span))
        else:
            intra = 0.6 + 0.4 * min(1.0, self._fine_steps / max(1, self.config.max_fine_steps))
        return max(0.0, min(1.0, (self._cursor + intra) / len(self._schedule)))

    def build_profile(self, headphones_model: str = "Walker WBT-83") -> HearingProfile:
        """Assemble HearingProfile using ISO 226 offsets and a shared L/R median reference."""
        adjusted_dbfs: dict[tuple[EarChannel, int], float] = {
            (ear, band_hz): self.thresholds_dbfs[(ear, band_hz)]
            - ISO226_OFFSET_DB.get(band_hz, 0.0)
            for ear in self.ears
            for band_hz in self.config.bands_hz
            if (ear, band_hz) in self.thresholds_dbfs
        }
        all_adjusted = list(adjusted_dbfs.values())
        ref_dbfs = float(np.median(all_adjusted)) if all_adjusted else 0.0

        bands: list[BandResult] = []
        for ear in self.ears:
            ear_items = [
                (band_hz, adjusted_dbfs[(ear, band_hz)])
                for band_hz in self.config.bands_hz
                if (ear, band_hz) in adjusted_dbfs
            ]
            if not ear_items:
                continue
            best_dbfs = min(adj for _hz, adj in ear_items)
            target_ears: list[Literal["left", "right"]] = (
                ["left", "right"] if ear == "binaural" else [ear]
            )
            for band_hz, adj in sorted(ear_items, key=lambda item: item[0]):
                rel_thr = round(max(0.0, adj - best_dbfs), 1)
                delta = adj - ref_dbfs
                if delta > 2.0:
                    gain = round(min(10.0, (delta - 2.0) * 0.5), 1)
                elif delta < -2.0:
                    gain = round(max(-6.0, (delta + 2.0) * 0.4), 1)
                else:
                    gain = 0.0
                for target_ear in target_ears:
                    bands.append(
                        BandResult(
                            band_hz=band_hz,
                            ear=target_ear,
                            voice_gender="combined",
                            threshold_db=rel_thr,
                            recommended_gain_db=gain,
                        )
                    )

        return HearingProfile(
            timestamp=datetime.now(UTC),
            headphones_model=headphones_model.strip() or "Walker WBT-83",
            settings=ProfileExportSettings(
                telephone_filter_300_3400hz=False,
                ear_mode=self.ear_mode,
            ),
            metrics=ProfileMetrics(
                din_srt_db_snr=None,
                confidence_score=1.0,
                false_alarm_rate=None,
            ),
            bands=bands,
        )
