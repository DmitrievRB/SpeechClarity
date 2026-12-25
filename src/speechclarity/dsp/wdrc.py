"""Two-band streaming WDRC compressor with LR2 crossover and noise-floor gate."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

_CROSSOVER_HZ = 1500.0
_COMP_KNEE_DB = 6.0
_LOW_ATTACK_MS = 5.0
_LOW_RELEASE_MS = 80.0
_HIGH_ATTACK_MS = 3.0
_HIGH_RELEASE_MS = 35.0
_NOISE_FLOOR_OPEN_DB = -52.0
_NOISE_FLOOR_CLOSED_DB = -64.0
_ENV_FLOOR = 1e-12


def _build_lr2_crossover(
    crossover_hz: float, sample_rate_hz: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build 2nd-order Linkwitz-Riley LP/HP SOS pair (low - high is exact all-pass)."""
    if crossover_hz <= 0.0 or crossover_hz >= sample_rate_hz / 2.0:
        return None
    lp1 = signal.butter(1, crossover_hz, btype="lowpass", fs=sample_rate_hz, output="sos")
    hp1 = signal.butter(1, crossover_hz, btype="highpass", fs=sample_rate_hz, output="sos")
    return np.vstack((lp1, lp1)), np.vstack((hp1, hp1))


def _compress_band(
    band: np.ndarray,
    dynamic_boost: float,
    env_state: float,
    attack_coeff: float,
    release_coeff: float,
) -> tuple[np.ndarray, float]:
    """Apply soft-knee WDRC with noise-floor makeup gating to one band."""
    t = max(0.0, min(10.0, float(dynamic_boost))) / 10.0
    threshold_db = -10.0 - 20.0 * t
    ratio = 1.0 + 3.0 * t
    slope = 1.0 - 1.0 / ratio
    makeup_db = 10.0 * t
    half_knee = 0.5 * _COMP_KNEE_DB

    detector = np.max(np.abs(band), axis=1).tolist()
    env = env_state
    att_b = 1.0 - attack_coeff
    rel_b = 1.0 - release_coeff
    env_arr = np.empty(len(detector), dtype=np.float64)
    for idx, peak in enumerate(detector):
        if peak > env:
            env = att_b * peak + attack_coeff * env
        else:
            env = rel_b * peak + release_coeff * env
        env_arr[idx] = env

    env_db = 20.0 * np.log10(np.maximum(env_arr, _ENV_FLOOR))
    over_db = env_db - threshold_db
    gain_reduction_db = np.where(
        over_db < -half_knee,
        0.0,
        np.where(
            over_db <= half_knee,
            slope * np.square(over_db + half_knee) / (2.0 * _COMP_KNEE_DB),
            slope * over_db,
        ),
    )
    gate = np.clip(
        (env_db - _NOISE_FLOOR_CLOSED_DB) / (_NOISE_FLOOR_OPEN_DB - _NOISE_FLOOR_CLOSED_DB),
        0.0,
        1.0,
    )
    gain_linear = np.power(10.0, (makeup_db * gate - gain_reduction_db) / 20.0)
    return band * gain_linear[:, None], env


class TwoBandWDRC:
    """Stateful 2-band WDRC: loud vowels (<1.5 kHz) do not duck consonants (>1.5 kHz)."""

    def __init__(self, sample_rate_hz: int) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self._xover = _build_lr2_crossover(_CROSSOVER_HZ, self.sample_rate_hz)
        self._low_att = math.exp(-1.0 / (0.001 * _LOW_ATTACK_MS * self.sample_rate_hz))
        self._low_rel = math.exp(-1.0 / (0.001 * _LOW_RELEASE_MS * self.sample_rate_hz))
        self._high_att = math.exp(-1.0 / (0.001 * _HIGH_ATTACK_MS * self.sample_rate_hz))
        self._high_rel = math.exp(-1.0 / (0.001 * _HIGH_RELEASE_MS * self.sample_rate_hz))
        self._n_sec = self._xover[0].shape[0] if self._xover is not None else 0
        self.reset()

    def reset(self) -> None:
        self._env_low = 0.0
        self._env_high = 0.0
        if self._n_sec > 0:
            self._lp_zi_l = np.zeros((self._n_sec, 2), dtype=np.float64)
            self._hp_zi_l = np.zeros((self._n_sec, 2), dtype=np.float64)
            self._lp_zi_r = np.zeros((self._n_sec, 2), dtype=np.float64)
            self._hp_zi_r = np.zeros((self._n_sec, 2), dtype=np.float64)
            self._lp_zi_m = np.zeros((self._n_sec, 2), dtype=np.float64)
            self._hp_zi_m = np.zeros((self._n_sec, 2), dtype=np.float64)

    def process(self, data: np.ndarray, dynamic_boost: float, *, is_mono: bool) -> np.ndarray:
        """Process (N, 1) mono or (N, 2) stereo float64 audio in place-safe manner."""
        if dynamic_boost <= 1e-6 or data.shape[0] == 0:
            self.reset()
            return data

        if self._xover is None:
            out, self._env_low = _compress_band(
                data, dynamic_boost, self._env_low, self._low_att, self._low_rel
            )
            return out

        lp_sos, hp_sos = self._xover
        if is_mono:
            low_m, self._lp_zi_m = signal.sosfilt(lp_sos, data[:, 0], zi=self._lp_zi_m)
            high_m, self._hp_zi_m = signal.sosfilt(hp_sos, data[:, 0], zi=self._hp_zi_m)
            low_band = low_m[:, None]
            high_band = high_m[:, None]
        else:
            low_l, self._lp_zi_l = signal.sosfilt(lp_sos, data[:, 0], zi=self._lp_zi_l)
            high_l, self._hp_zi_l = signal.sosfilt(hp_sos, data[:, 0], zi=self._hp_zi_l)
            low_r, self._lp_zi_r = signal.sosfilt(lp_sos, data[:, 1], zi=self._lp_zi_r)
            high_r, self._hp_zi_r = signal.sosfilt(hp_sos, data[:, 1], zi=self._hp_zi_r)
            low_band = np.column_stack((low_l, low_r))
            high_band = np.column_stack((high_l, high_r))

        low_out, self._env_low = _compress_band(
            low_band, dynamic_boost, self._env_low, self._low_att, self._low_rel
        )
        high_out, self._env_high = _compress_band(
            high_band, dynamic_boost, self._env_high, self._high_att, self._high_rel
        )
        # Subtract HP from LP to preserve LR2 exact flat all-pass magnitude sum.
        return low_out - high_out
