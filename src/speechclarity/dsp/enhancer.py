"""Stateful streaming and batch sound enhancer DSP engine (no Qt or audio I/O)."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping

import numpy as np
from scipy import signal

from speechclarity.config import DEFAULT_BANDS_HZ, SAMPLE_RATE_HZ
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.filters import soft_limit
from speechclarity.dsp.wdrc import TwoBandWDRC

_IDENTITY_SOS = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
_EQ_Q = 1.414
_CLARITY_PEAK_HZ = 4000.0
_CLARITY_PEAK_Q = 0.75
_CLARITY_PEAK_MAX_DB = 4.0
_CLARITY_SHELF_HZ = 3200.0
_CLARITY_SHELF_Q = 0.707
_CLARITY_SHELF_MAX_DB = 2.8
_HEADROOM_SAFE_PEAK_DB = 12.0
_HEADROOM_MAX_CUT_DB = 12.0


def _peaking_sos(center_hz: float, gain_db: float, q: float, sample_rate_hz: int) -> np.ndarray:
    """Build one normalized RBJ peaking EQ second-order section."""
    if abs(gain_db) < 1e-6:
        return _IDENTITY_SOS.copy()
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * center_hz / sample_rate_hz
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _high_shelf_sos(center_hz: float, gain_db: float, q: float, sample_rate_hz: int) -> np.ndarray:
    """Build one normalized RBJ high-shelf second-order section."""
    if abs(gain_db) < 1e-6:
        return _IDENTITY_SOS.copy()
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * center_hz / sample_rate_hz
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _build_channel_sos(
    eq_gains_db: Mapping[int, float],
    clarity: float,
    sample_rate_hz: int,
    eq_bands: tuple[int, ...],
) -> np.ndarray:
    """Build fixed-shape SOS cascade (per-band EQ + clarity presence/shelf)."""
    nyquist = sample_rate_hz / 2.0
    rows = [
        _peaking_sos(float(freq_hz), float(eq_gains_db.get(freq_hz, 0.0)), _EQ_Q, sample_rate_hz)
        for freq_hz in eq_bands
    ]
    clarity_norm = max(0.0, min(10.0, float(clarity))) / 10.0
    if _CLARITY_PEAK_HZ < nyquist:
        rows.append(
            _peaking_sos(
                _CLARITY_PEAK_HZ,
                clarity_norm * _CLARITY_PEAK_MAX_DB,
                _CLARITY_PEAK_Q,
                sample_rate_hz,
            )
        )
    if _CLARITY_SHELF_HZ < nyquist:
        rows.append(
            _high_shelf_sos(
                _CLARITY_SHELF_HZ,
                clarity_norm * _CLARITY_SHELF_MAX_DB,
                _CLARITY_SHELF_Q,
                sample_rate_hz,
            )
        )
    if not rows:
        return _IDENTITY_SOS.reshape(1, 6).copy()
    return np.vstack(rows)


def _compute_headroom_gain(
    sos_left: np.ndarray,
    sos_right: np.ndarray,
    eq_bands: tuple[int, ...],
    sample_rate_hz: int,
) -> float:
    """Attenuate before WDRC/limiter only when combined EQ + Clarity exceeds +12 dB."""
    if not eq_bands:
        return 1.0
    _, resp_l = signal.sosfreqz(sos_left, worN=list(eq_bands), fs=sample_rate_hz)
    _, resp_r = signal.sosfreqz(sos_right, worN=list(eq_bands), fs=sample_rate_hz)
    peak_mag = float(max(np.max(np.abs(resp_l)), np.max(np.abs(resp_r))))
    if peak_mag <= 1e-12:
        return 1.0
    max_boost_db = 20.0 * math.log10(peak_mag)
    if max_boost_db <= _HEADROOM_SAFE_PEAK_DB:
        return 1.0
    cut_db = min(_HEADROOM_MAX_CUT_DB, max_boost_db - _HEADROOM_SAFE_PEAK_DB)
    return 10.0 ** (-cut_db / 20.0)


def _validate_audio_shape(samples: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None], True
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr, False
    raise ValueError(f"Expected mono (N,) or stereo (N, 2) audio, got shape {arr.shape}")


class EnhancerProcessor:
    """Thread-safe stateful FXSound-style processor for arbitrary chunk sizes.

    Chain: L/R peaking EQ -> Clarity presence/high-shelf (capped for hearing safety)
    -> Auto-headroom (> +12 dB) -> 2-band WDRC (<1.5 kHz / >1.5 kHz with noise-floor
    gate) -> Output volume (dB) -> soft_limit.
    """

    def __init__(
        self,
        settings: SoundEnhancerSettings | None = None,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
    ) -> None:
        if sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        self.sample_rate_hz = int(sample_rate_hz)
        nyquist = self.sample_rate_hz / 2.0
        self._eq_bands = tuple(b for b in DEFAULT_BANDS_HZ if 0.0 < b < nyquist)
        self._wdrc = TwoBandWDRC(self.sample_rate_hz)
        self._lock = threading.Lock()

        initial = settings if settings is not None else SoundEnhancerSettings()
        self._settings = initial.model_copy(deep=True)
        self._sos_left, self._sos_right, self._sos_mono, self._headroom_gain = (
            self._compile_filters(self._settings)
        )
        n_sections = self._sos_left.shape[0]
        self._zi_left = np.zeros((n_sections, 2), dtype=np.float64)
        self._zi_right = np.zeros((n_sections, 2), dtype=np.float64)
        self._zi_mono = np.zeros((n_sections, 2), dtype=np.float64)
        self._was_enabled = bool(self._settings.enabled)

    @property
    def settings(self) -> SoundEnhancerSettings:
        with self._lock:
            return self._settings.model_copy(deep=True)

    @property
    def headroom_gain_db(self) -> float:
        """Current auto-headroom attenuation applied before WDRC (0.0 or negative dB)."""
        with self._lock:
            return round(20.0 * math.log10(max(self._headroom_gain, 1e-12)), 2)

    def _compile_filters(
        self, settings: SoundEnhancerSettings
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mono_gains = {
            b: 0.5 * (settings.eq_left_db.get(b, 0.0) + settings.eq_right_db.get(b, 0.0))
            for b in self._eq_bands
        }
        sos_l = _build_channel_sos(
            settings.eq_left_db, settings.clarity, self.sample_rate_hz, self._eq_bands
        )
        sos_r = _build_channel_sos(
            settings.eq_right_db, settings.clarity, self.sample_rate_hz, self._eq_bands
        )
        sos_m = _build_channel_sos(
            mono_gains, settings.clarity, self.sample_rate_hz, self._eq_bands
        )
        headroom = _compute_headroom_gain(sos_l, sos_r, self._eq_bands, self.sample_rate_hz)
        return sos_l, sos_r, sos_m, headroom

    def update_settings(self, settings: SoundEnhancerSettings) -> None:
        """Hot-update EQ, clarity, dynamic boost, volume, and bypass without resetting zi."""
        copied = settings.model_copy(deep=True)
        sos_l, sos_r, sos_m, headroom = self._compile_filters(copied)
        with self._lock:
            self._settings = copied
            self._sos_left = sos_l
            self._sos_right = sos_r
            self._sos_mono = sos_m
            self._headroom_gain = headroom

    def reset(self) -> None:
        """Zero all filter delay lines and WDRC states."""
        with self._lock:
            self._zi_left.fill(0.0)
            self._zi_right.fill(0.0)
            self._zi_mono.fill(0.0)
            self._wdrc.reset()

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Process a mono (N,) or stereo (N, 2) chunk into safe float32 output."""
        data, is_mono = _validate_audio_shape(chunk)
        if data.shape[0] == 0:
            return np.zeros((0,) if is_mono else (0, 2), dtype=np.float32)

        with self._lock:
            enabled = bool(self._settings.enabled)
            if not enabled:
                if self._was_enabled:
                    self._zi_left.fill(0.0)
                    self._zi_right.fill(0.0)
                    self._zi_mono.fill(0.0)
                    self._wdrc.reset()
                    self._was_enabled = False
                clipped = np.clip(data, -1.0, 1.0).astype(np.float32, copy=False)
                return clipped[:, 0] if is_mono else clipped

            self._was_enabled = True
            if is_mono:
                filtered, self._zi_mono = signal.sosfilt(
                    self._sos_mono, data[:, 0], zi=self._zi_mono
                )
                work = filtered[:, None]
            else:
                left, self._zi_left = signal.sosfilt(
                    self._sos_left, data[:, 0], zi=self._zi_left
                )
                right, self._zi_right = signal.sosfilt(
                    self._sos_right, data[:, 1], zi=self._zi_right
                )
                work = np.column_stack((left, right))

            if self._headroom_gain < 1.0:
                work = work * self._headroom_gain
            work = self._wdrc.process(work, self._settings.dynamic_boost, is_mono=is_mono)
            volume_gain = 10.0 ** (float(self._settings.volume_db) / 20.0)
            work = work * volume_gain

        limited = soft_limit(work, ceiling=1.0).astype(np.float32, copy=False)
        return limited[:, 0] if is_mono else limited


def apply_enhancer(
    samples: np.ndarray,
    settings: SoundEnhancerSettings,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Batch-process mono (N,) or stereo (N, 2) audio with SoundEnhancerSettings."""
    processor = EnhancerProcessor(settings=settings, sample_rate_hz=sample_rate_hz)
    return processor.process(samples)
