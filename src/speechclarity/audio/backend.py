"""Audio backend protocol, device descriptor, and buffer validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Descriptor for an available stereo audio output device."""

    index: int
    name: str
    max_output_channels: int
    default_sample_rate: float


@runtime_checkable
class AudioBackend(Protocol):
    """Hardware-independent audio playback interface."""

    sample_rate_hz: int

    def play(
        self,
        audio: np.ndarray,
        sample_rate_hz: int | None = None,
        blocking: bool = True,
    ) -> None:
        """Play a stereo float32 (N, 2) buffer."""
        ...

    def stop(self) -> None:
        """Stop active playback immediately."""
        ...

    def list_output_devices(self) -> list[AudioDeviceInfo]:
        """Return available output devices supporting stereo playback."""
        ...


def validate_stereo_buffer(audio: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    """Validate stereo shape, finiteness, sample rate, and peak <= 1.0."""
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected stereo audio with shape (N, 2), got {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Audio buffer contains NaN or Inf values")
    if arr.size > 0:
        peak = float(np.max(np.abs(arr)))
        if peak > 1.0 + 1e-5:
            raise ValueError(f"Audio buffer exceeds full scale: peak={peak:.6f} > 1.0")
        if peak > 1.0:
            arr = np.clip(arr, -1.0, 1.0)
    return arr
