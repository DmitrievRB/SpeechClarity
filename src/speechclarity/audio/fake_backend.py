"""In-memory fake audio backend for deterministic testing without hardware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from speechclarity.audio.backend import AudioDeviceInfo, validate_stereo_buffer
from speechclarity.config import SAMPLE_RATE_HZ


@dataclass(frozen=True, slots=True)
class PlayedAudio:
    """Record of a single playback call captured by FakeAudioBackend."""

    audio: np.ndarray
    sample_rate_hz: int
    blocking: bool
    peak_left: float
    peak_right: float
    duration_sec: float


class FakeAudioBackend:
    """Mock AudioBackend recording all buffers played for assertions."""

    def __init__(
        self,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
        devices: list[AudioDeviceInfo] | None = None,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.played: list[PlayedAudio] = []
        self.stop_calls: int = 0
        self.is_playing: bool = False
        self._devices = (
            list(devices)
            if devices is not None
            else [
                AudioDeviceInfo(
                    index=0,
                    name="Fake Output (Walker WBT-83)",
                    max_output_channels=2,
                    default_sample_rate=float(sample_rate_hz),
                )
            ]
        )

    def play(
        self,
        audio: np.ndarray,
        sample_rate_hz: int | None = None,
        blocking: bool = True,
    ) -> None:
        sr = self.sample_rate_hz if sample_rate_hz is None else sample_rate_hz
        validated = validate_stereo_buffer(audio, sr).copy()
        peak_left = float(np.max(np.abs(validated[:, 0]))) if validated.size else 0.0
        peak_right = float(np.max(np.abs(validated[:, 1]))) if validated.size else 0.0
        duration_sec = validated.shape[0] / float(sr)
        self.played.append(
            PlayedAudio(
                audio=validated,
                sample_rate_hz=sr,
                blocking=blocking,
                peak_left=peak_left,
                peak_right=peak_right,
                duration_sec=duration_sec,
            )
        )
        self.is_playing = not blocking

    def stop(self) -> None:
        self.stop_calls += 1
        self.is_playing = False

    def list_output_devices(self) -> list[AudioDeviceInfo]:
        return list(self._devices)

    def clear(self) -> None:
        self.played.clear()
        self.stop_calls = 0
        self.is_playing = False
