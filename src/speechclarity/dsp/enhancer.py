"""Stateful streaming and batch sound enhancer DSP engine (no Qt or audio I/O)."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping

import numpy as np
from scipy import signal

from speechclarity.audio.level_ring import BlockFeatureRing
from speechclarity.config import DEFAULT_BANDS_HZ, SAMPLE_RATE_HZ
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.filters import soft_limit
from speechclarity.dsp.rnnoise import (
    RnnoiseBackend,
    RnnoiseStatus,
    StreamingRnnoiseProcessor,
)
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
_TRIM_RAMP_MS = 30.0
_SPEECH_BAND_LOW_HZ = 300.0
_SPEECH_BAND_HIGH_HZ = 3400.0
_RINGBACK_NOTCH_LOW_HZ = 390.0
_RINGBACK_NOTCH_HIGH_HZ = 510.0
_TOTAL_VOL_MIN_DB = -18.0
_TOTAL_VOL_MAX_DB = 12.0
_CALL_TRIM_MIN_ABS_DB = -30.0
_CALL_TRIM_MAX_ABS_DB = 30.0
_INITIAL_TRIM_BUF_SIZE = 4096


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
        *,
        rnnoise_factory: Callable[[], RnnoiseBackend | None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        initial = settings if settings is not None else SoundEnhancerSettings()
        self._settings = initial.model_copy(deep=True)
        self._was_enabled = bool(self._settings.enabled)
        self._call_trim_db = 0.0
        self._current_trim_gain = 1.0
        self._target_trim_gain = 1.0
        self._ramp_remaining = 0
        self._ramp_step = 0.0
        self._metering_enabled = False
        self._bp_needs_reset = False
        self._feature_ring = BlockFeatureRing(capacity=1024)
        self._rnnoise = StreamingRnnoiseProcessor(
            sample_rate_hz=sample_rate_hz,
            backend_factory=rnnoise_factory,
        )
        self._configure_for_sample_rate(sample_rate_hz)

    def _build_bp_sos(self, sample_rate_hz: int) -> np.ndarray:
        nyquist = sample_rate_hz / 2.0
        if 0.0 < _SPEECH_BAND_LOW_HZ < _SPEECH_BAND_HIGH_HZ < nyquist:
            bp_sos = signal.butter(
                2,
                [_SPEECH_BAND_LOW_HZ, _SPEECH_BAND_HIGH_HZ],
                btype="bandpass",
                fs=sample_rate_hz,
                output="sos",
            )
            if 0.0 < _RINGBACK_NOTCH_LOW_HZ < _RINGBACK_NOTCH_HIGH_HZ < nyquist:
                notch_sos = signal.butter(
                    2,
                    [_RINGBACK_NOTCH_LOW_HZ, _RINGBACK_NOTCH_HIGH_HZ],
                    btype="bandstop",
                    fs=sample_rate_hz,
                    output="sos",
                )
                return np.vstack((bp_sos, notch_sos))
            return bp_sos
        return _IDENTITY_SOS.reshape(1, 6).copy()

    def _configure_for_sample_rate(self, sample_rate_hz: int) -> None:
        if sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        sr = int(sample_rate_hz)
        nyquist = sr / 2.0
        self.sample_rate_hz = sr
        self._eq_bands = tuple(b for b in DEFAULT_BANDS_HZ if 0.0 < b < nyquist)
        self._wdrc = TwoBandWDRC(sr)
        self._sos_left, self._sos_right, self._sos_mono, self._headroom_gain = (
            self._compile_filters(self._settings)
        )
        n_sections = self._sos_left.shape[0]
        self._zi_left = np.zeros((n_sections, 2), dtype=np.float64)
        self._zi_right = np.zeros((n_sections, 2), dtype=np.float64)
        self._zi_mono = np.zeros((n_sections, 2), dtype=np.float64)
        self._ramp_samples = max(1, int(round(0.001 * _TRIM_RAMP_MS * sr)))
        buf_cap = max(_INITIAL_TRIM_BUF_SIZE, self._ramp_samples)
        self._trim_buf = np.empty(buf_cap, dtype=np.float64)
        self._ramp_indices = np.arange(1, buf_cap + 1, dtype=np.float64)
        self._bp_sos = self._build_bp_sos(sr)
        self._bp_zi = np.zeros((self._bp_sos.shape[0], 2), dtype=np.float64)
        self._rnnoise.reconfigure_sample_rate(sr)

    def reconfigure_sample_rate(self, sample_rate_hz: int) -> None:
        """Recalculate all filter, WDRC, and ramp coefficients for a new sample rate."""
        sr = int(sample_rate_hz)
        with self._lock:
            if sr == self.sample_rate_hz:
                return
            self._configure_for_sample_rate(sr)
            target = self._compute_trim_target_gain(
                float(self._settings.volume_db), self._call_trim_db
            )
            self._current_trim_gain = target
            self._target_trim_gain = target
            self._ramp_remaining = 0
            self._ramp_step = 0.0

    @property
    def settings(self) -> SoundEnhancerSettings:
        with self._lock:
            return self._settings.model_copy(deep=True)

    @property
    def call_trim_db(self) -> float:
        """Current target relative call trim offset in dB."""
        with self._lock:
            return self._call_trim_db

    @property
    def metering_enabled(self) -> bool:
        """Whether pre/post-WDRC block feature metering is active."""
        with self._lock:
            return self._metering_enabled

    @property
    def feature_ring(self) -> BlockFeatureRing:
        """SPSC ring buffer populated when metering_enabled is True."""
        return self._feature_ring

    def set_call_trim_db(self, db: float) -> None:
        """Atomically update relative call trim target without recompiling filters."""
        val = float(db)
        if not math.isfinite(val):
            raise ValueError(f"call_trim_db must be finite, got {db}")
        clamped = max(_CALL_TRIM_MIN_ABS_DB, min(_CALL_TRIM_MAX_ABS_DB, val))
        with self._lock:
            self._call_trim_db = clamped

    def set_metering_enabled(self, enabled: bool) -> None:
        """Toggle pre/post-WDRC feature metering (zero DSP overhead when False)."""
        flag = bool(enabled)
        with self._lock:
            if flag and not self._metering_enabled:
                self._bp_needs_reset = True
            self._metering_enabled = flag

    def _compute_trim_target_gain(self, volume_db: float, trim_db: float) -> float:
        if abs(trim_db) < 1e-9:
            return 1.0
        total_db = max(_TOTAL_VOL_MIN_DB, min(_TOTAL_VOL_MAX_DB, volume_db + trim_db))
        return 10.0 ** ((total_db - volume_db) / 20.0)

    def _apply_trim_ramp(self, work: np.ndarray, target_gain: float) -> np.ndarray:
        if target_gain != self._target_trim_gain:
            self._target_trim_gain = target_gain
            self._ramp_remaining = self._ramp_samples
            self._ramp_step = (target_gain - self._current_trim_gain) / self._ramp_samples

        if self._ramp_remaining <= 0:
            if target_gain == 1.0:
                return work
            return work * target_gain

        n = work.shape[0]
        if n > self._trim_buf.size:
            new_cap = n
            self._trim_buf = np.empty(new_cap, dtype=np.float64)
            self._ramp_indices = np.arange(1, new_cap + 1, dtype=np.float64)

        buf = self._trim_buf[:n]
        r = self._ramp_remaining
        if n <= r:
            buf[:] = self._current_trim_gain + self._ramp_step * self._ramp_indices[:n]
            self._current_trim_gain = float(buf[-1])
            self._ramp_remaining = r - n
            if self._ramp_remaining == 0:
                self._current_trim_gain = self._target_trim_gain
        else:
            buf[:r] = self._current_trim_gain + self._ramp_step * self._ramp_indices[:r]
            buf[r:] = self._target_trim_gain
            self._current_trim_gain = self._target_trim_gain
            self._ramp_remaining = 0
        return work * buf[:, None]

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

    def rnnoise_status(self) -> RnnoiseStatus:
        """Return honest runtime status of optional RNNoise denoising."""
        with self._lock:
            return self._rnnoise.status(enabled=bool(self._settings.rnnoise_enabled))

    def reset(self) -> None:
        """Zero all filter delay lines and WDRC states."""
        with self._lock:
            self._zi_left.fill(0.0)
            self._zi_right.fill(0.0)
            self._zi_mono.fill(0.0)
            self._bp_zi.fill(0.0)
            self._wdrc.reset()
            self._rnnoise.reset()
            target = self._compute_trim_target_gain(
                float(self._settings.volume_db), self._call_trim_db
            )
            self._current_trim_gain = target
            self._target_trim_gain = target
            self._ramp_remaining = 0
            self._ramp_step = 0.0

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
                    self._bp_zi.fill(0.0)
                    self._wdrc.reset()
                    self._rnnoise.reset()
                    self._was_enabled = False
                clipped = np.clip(data, -1.0, 1.0).astype(np.float32, copy=False)
                return clipped[:, 0] if is_mono else clipped

            self._was_enabled = True
            clean_data = self._rnnoise.process(
                data,
                enabled=bool(self._settings.rnnoise_enabled),
                is_mono=is_mono,
            )
            metering = self._metering_enabled
            pre_energy = 0.0
            speech_band_energy = 0.0
            if metering:
                if self._bp_needs_reset:
                    self._bp_zi.fill(0.0)
                    self._bp_needs_reset = False
                if is_mono:
                    mono_in = clean_data[:, 0]
                    pre_energy = float(np.mean(np.square(mono_in)))
                else:
                    pre_energy = 0.5 * (
                        float(np.mean(np.square(clean_data[:, 0])))
                        + float(np.mean(np.square(clean_data[:, 1])))
                    )
                    mono_in = 0.5 * (clean_data[:, 0] + clean_data[:, 1])
                band_sig, self._bp_zi = signal.sosfilt(self._bp_sos, mono_in, zi=self._bp_zi)
                speech_band_energy = float(np.mean(np.square(band_sig)))

            if is_mono:
                filtered, self._zi_mono = signal.sosfilt(
                    self._sos_mono, clean_data[:, 0], zi=self._zi_mono
                )
                work = filtered[:, None]
            else:
                left, self._zi_left = signal.sosfilt(
                    self._sos_left, clean_data[:, 0], zi=self._zi_left
                )
                right, self._zi_right = signal.sosfilt(
                    self._sos_right, clean_data[:, 1], zi=self._zi_right
                )
                work = np.column_stack((left, right))

            if self._headroom_gain < 1.0:
                work = work * self._headroom_gain
            work = self._wdrc.process(work, self._settings.dynamic_boost, is_mono=is_mono)

            if metering:
                if is_mono:
                    post_energy = float(np.mean(np.square(work[:, 0])))
                    post_peak = float(np.max(np.abs(work[:, 0])))
                else:
                    post_energy = 0.5 * (
                        float(np.mean(np.square(work[:, 0])))
                        + float(np.mean(np.square(work[:, 1])))
                    )
                    post_peak = float(np.max(np.abs(work)))
                self._feature_ring.push(
                    pre_energy,
                    speech_band_energy,
                    post_energy,
                    post_peak,
                    data.shape[0] / self.sample_rate_hz,
                )

            volume_db = float(self._settings.volume_db)
            target_trim_gain = self._compute_trim_target_gain(volume_db, self._call_trim_db)
            work = self._apply_trim_ramp(work, target_trim_gain)
            volume_gain = 10.0 ** (volume_db / 20.0)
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
