"""sounddevice-backed stereo audio playback implementation."""

from __future__ import annotations

import numpy as np
import sounddevice as sd

from speechclarity.audio.backend import AudioDeviceInfo, validate_stereo_buffer
from speechclarity.audio.devices import match_output_device, query_all_devices
from speechclarity.config import SAMPLE_RATE_HZ


class SoundDeviceBackend:
    """Low-latency local stereo playback via PortAudio / sounddevice."""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
    ) -> None:
        self.device = device
        self.sample_rate_hz = sample_rate_hz

    def set_output_device(self, name: str | None, hostapi: str | None = None) -> None:
        """Bind playback to a matching physical device index, or None for default."""
        if not name:
            self.device = None
            return
        matched = match_output_device(
            query_all_devices(sd),
            name,
            preferred_hostapi_name=hostapi,
        )
        self.device = matched.index if matched is not None else None

    def play(
        self,
        audio: np.ndarray,
        sample_rate_hz: int | None = None,
        blocking: bool = True,
    ) -> None:
        sr = self.sample_rate_hz if sample_rate_hz is None else sample_rate_hz
        validated = validate_stereo_buffer(audio, sr)
        if validated.shape[0] == 0:
            return
        sd.play(validated, samplerate=sr, device=self.device)
        if blocking:
            sd.wait()

    def stop(self) -> None:
        sd.stop()

    def list_output_devices(self) -> list[AudioDeviceInfo]:
        raw_devices = sd.query_devices()
        result: list[AudioDeviceInfo] = []
        for idx, dev in enumerate(raw_devices):
            max_out = int(dev.get("max_output_channels", 0))
            if max_out >= 2:
                result.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=str(dev.get("name", f"Device {idx}")),
                        max_output_channels=max_out,
                        default_sample_rate=float(
                            dev.get("default_samplerate", self.sample_rate_hz)
                        ),
                    )
                )
        return result
