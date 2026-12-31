"""Active speech level meter using pre-WDRC gating and post-WDRC energy (no Qt)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from speechclarity.audio.level_ring import BlockFeatures

_ENERGY_FLOOR = 1e-12
_NOISE_INIT_DB = -70.0
_NOISE_WINDOW_SEC = 10.0
_NOISE_SMOOTH_TAU_SEC = 0.4
_INITIAL_NOISE_CALIB_SEC = 1.5
_MAX_INIT_NOISE_CALIB_DB = -45.0
_MAX_STEADY_NOISE_CALIB_DB = -35.0
_ABS_ACTIVE_FLOOR_DB = -55.0
_SNR_GATE_DB = 10.0
_MIN_SPEECH_BAND_RATIO = 0.06
_HANGOVER_SEC = 0.200
_MOD_WINDOW_SEC = 0.8
_MOD_MIN_ACTIVE_FRACTION = 0.30
_MOD_MIN_STD_DB = 3.5
_TRIM_TOP_FRACTION = 0.05
_FULL_CONFIDENCE_SEC = 2.5
_MAX_STORED_FRAMES = 6000
_RECENT_WINDOW_SEC = 4.0
_RECENT_MIN_ACTIVE_SEC = 1.5


def _energy_to_db(energy: float) -> float:
    return 10.0 * math.log10(max(float(energy), _ENERGY_FLOOR))


def _amp_to_db(amp: float) -> float:
    return 20.0 * math.log10(max(float(amp), 1e-6))


@dataclass(frozen=True, slots=True)
class MeterSnapshot:
    """Point-in-time summary of accumulated speech activity and level estimates."""

    active_sec: float
    wall_sec: float
    active_level_db: float | None
    post_noise_db: float
    peak_p99_db: float | None
    confidence: float
    is_speech_now: bool
    recent_active_sec: float = 0.0
    recent_level_db: float | None = None
    recent_peak_p99_db: float | None = None


class SpeechLevelMeter:
    """ITU-T P.56-inspired speech activity detector and trimmed-energy level estimator."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear all windows, counters, and adaptive noise-floor estimates."""
        self._wall_sec = 0.0
        self._active_sec = 0.0
        self._pre_noise_db = _NOISE_INIT_DB
        self._post_noise_db = _NOISE_INIT_DB
        self._noise_window: deque[tuple[float, float, float]] = deque()
        self._noise_window_sec = 0.0
        self._hangover_remaining = 0.0
        self._is_speech_now = False

        # Pending 0.8 s modulation window entries: (pre_db, post_energy, post_peak, dt, active)
        self._mod_frames: list[tuple[float, float, float, float, bool]] = []
        self._mod_window_sec = 0.0
        self._accepted_windows = 0
        self._failed_mod_windows = 0

        self._active_post_energies: list[float] = []
        self._active_post_peaks: list[float] = []
        self._recent_active: deque[tuple[float, float, float]] = deque()
        self._recent_active_sec = 0.0

    def _update_noise_floor(self, pre_db: float, post_db: float, dt: float) -> None:
        self._noise_window.append((pre_db, post_db, dt))
        self._noise_window_sec += dt
        while self._noise_window_sec > _NOISE_WINDOW_SEC and len(self._noise_window) > 1:
            _, _, old_dt = self._noise_window.popleft()
            self._noise_window_sec -= old_dt

        pre_vals = [item[0] for item in self._noise_window]
        post_vals = [item[1] for item in self._noise_window]
        p10_pre = max(-90.0, min(0.0, float(np.percentile(pre_vals, 10))))
        p10_post = max(-90.0, min(0.0, float(np.percentile(post_vals, 10))))
        alpha = 1.0 - math.exp(-dt / _NOISE_SMOOTH_TAU_SEC)
        self._pre_noise_db += alpha * (p10_pre - self._pre_noise_db)
        self._post_noise_db += alpha * (p10_post - self._post_noise_db)

    def _flush_modulation_window(self) -> None:
        frames = self._mod_frames
        self._mod_frames = []
        self._mod_window_sec = 0.0
        if not frames:
            return

        total_dt = sum(item[3] for item in frames)
        if total_dt <= 0.0:
            return
        active_dt = sum(item[3] for item in frames if item[4])
        if (active_dt / total_dt) < _MOD_MIN_ACTIVE_FRACTION:
            return

        pre_db_arr = np.array([item[0] for item in frames], dtype=np.float64)
        if float(np.std(pre_db_arr)) < _MOD_MIN_STD_DB:
            self._failed_mod_windows += 1
            for pre_db, post_e, _, frame_dt, _ in frames:
                if pre_db <= _MAX_STEADY_NOISE_CALIB_DB:
                    self._update_noise_floor(pre_db, _energy_to_db(post_e), frame_dt)
            return

        self._accepted_windows += 1
        self._active_sec += active_dt
        for _, post_e, post_p, frame_dt, is_active in frames:
            if is_active:
                self._active_post_energies.append(post_e)
                self._active_post_peaks.append(post_p)
                self._recent_active.append((post_e, post_p, frame_dt))
                self._recent_active_sec += frame_dt
        while self._recent_active_sec > _RECENT_WINDOW_SEC and len(self._recent_active) > 1:
            _, _, old_dt = self._recent_active.popleft()
            self._recent_active_sec -= old_dt
        if len(self._active_post_energies) > _MAX_STORED_FRAMES:
            del self._active_post_energies[:-_MAX_STORED_FRAMES]
            del self._active_post_peaks[:-_MAX_STORED_FRAMES]

    def push(self, frames: BlockFeatures) -> MeterSnapshot:
        """Ingest a batch of block metering features and return the updated snapshot."""
        count = len(frames)
        for i in range(count):
            dt = float(frames.dt_sec[i])
            if not math.isfinite(dt) or dt <= 0.0:
                continue
            pre_e = max(0.0, float(frames.pre_energy[i]))
            band_e = max(0.0, float(frames.speech_band_energy[i]))
            post_e = max(0.0, float(frames.post_energy[i]))
            post_p = max(0.0, float(frames.post_peak[i]))

            pre_db = _energy_to_db(pre_e)
            post_db = _energy_to_db(post_e)
            self._wall_sec += dt

            band_ratio = band_e / max(pre_e, _ENERGY_FLOOR)
            threshold_db = max(self._pre_noise_db + _SNR_GATE_DB, _ABS_ACTIVE_FLOOR_DB)
            raw_active = (pre_db > threshold_db) and (band_ratio >= _MIN_SPEECH_BAND_RATIO)

            # Update noise floor on non-speech, below-floor, or quiet startup frames.
            if (
                not raw_active
                or pre_db <= self._pre_noise_db
                or (
                    self._active_sec == 0.0
                    and self._wall_sec <= _INITIAL_NOISE_CALIB_SEC
                    and pre_db <= _MAX_INIT_NOISE_CALIB_DB
                )
            ):
                self._update_noise_floor(pre_db, post_db, dt)

            if raw_active:
                is_active = True
                self._hangover_remaining = _HANGOVER_SEC
            elif self._hangover_remaining > 0.0:
                is_active = True
                self._hangover_remaining = max(0.0, self._hangover_remaining - dt)
            else:
                is_active = False

            self._is_speech_now = is_active
            self._mod_frames.append((pre_db, post_e, post_p, dt, is_active))
            self._mod_window_sec += dt
            if self._mod_window_sec >= _MOD_WINDOW_SEC:
                self._flush_modulation_window()

        return self.snapshot()

    def snapshot(self) -> MeterSnapshot:
        """Return current accumulated speech statistics without mutating state."""
        if not self._active_post_energies or self._active_sec <= 0.0:
            return MeterSnapshot(
                active_sec=round(self._active_sec, 4),
                wall_sec=round(self._wall_sec, 4),
                active_level_db=None,
                post_noise_db=round(self._post_noise_db, 2),
                peak_p99_db=None,
                confidence=0.0,
                is_speech_now=self._is_speech_now,
            )

        energies = np.sort(np.asarray(self._active_post_energies, dtype=np.float64))
        keep = max(1, int(math.floor(energies.size * (1.0 - _TRIM_TOP_FRACTION))))
        trimmed_mean = float(np.mean(energies[:keep]))
        active_level_db = _energy_to_db(trimmed_mean)

        peaks = np.asarray(self._active_post_peaks, dtype=np.float64)
        peak_p99_db = _amp_to_db(float(np.percentile(peaks, 99)))

        duration_score = min(1.0, self._active_sec / _FULL_CONFIDENCE_SEC)
        denom = max(1, self._accepted_windows + self._failed_mod_windows)
        mod_quality = self._accepted_windows / denom
        confidence = round(max(0.0, min(1.0, duration_score * mod_quality)), 3)

        recent_level_db: float | None = None
        recent_peak_p99_db: float | None = None
        if self._recent_active_sec >= _RECENT_MIN_ACTIVE_SEC and self._recent_active:
            r_energies = np.sort(
                np.asarray([item[0] for item in self._recent_active], dtype=np.float64)
            )
            r_keep = max(1, int(math.floor(r_energies.size * (1.0 - _TRIM_TOP_FRACTION))))
            recent_level_db = round(_energy_to_db(float(np.mean(r_energies[:r_keep]))), 2)
            r_peaks = np.asarray([item[1] for item in self._recent_active], dtype=np.float64)
            recent_peak_p99_db = round(_amp_to_db(float(np.percentile(r_peaks, 99))), 2)

        return MeterSnapshot(
            active_sec=round(self._active_sec, 4),
            wall_sec=round(self._wall_sec, 4),
            active_level_db=round(active_level_db, 2),
            post_noise_db=round(self._post_noise_db, 2),
            peak_p99_db=round(peak_p99_db, 2),
            confidence=confidence,
            is_speech_now=self._is_speech_now,
            recent_active_sec=round(self._recent_active_sec, 4),
            recent_level_db=recent_level_db,
            recent_peak_p99_db=recent_peak_p99_db,
        )
