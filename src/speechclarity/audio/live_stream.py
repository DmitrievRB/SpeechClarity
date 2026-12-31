"""Full-duplex live audio stream routing VB-Cable input through EnhancerProcessor."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import sounddevice as sd

from speechclarity.audio.devices import (
    StreamDeviceInfo,
    clean_device_label,
    find_vbcable_input_device,
    list_physical_output_devices,
    match_output_device,
    query_all_devices,
    resolve_stream_candidates,
    select_candidate_sample_rates,
)
from speechclarity.audio.fake_live_stream import FakeLiveStream, _to_stereo_float32
from speechclarity.audio.level_ring import BlockFeatureRing
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.enhancer import EnhancerProcessor

DEFAULT_LIVE_BLOCKSIZE = 512

__all__ = [
    "DEFAULT_LIVE_BLOCKSIZE",
    "FakeLiveStream",
    "LiveAudioStream",
    "SoundDeviceLiveStream",
    "StreamDeviceInfo",
    "find_vbcable_input_device",
    "list_physical_output_devices",
]


@runtime_checkable
class LiveAudioStream(Protocol):
    """Hardware-independent full-duplex enhancer stream interface."""

    sample_rate_hz: int
    is_running: bool
    is_bypassed: bool
    using_fallback: bool
    last_error: str | None

    def start(self) -> bool:
        """Start streaming; returns False when falling back safely."""
        ...

    def stop(self) -> None:
        """Stop active streaming cleanly."""
        ...

    def set_bypass(self, bypassed: bool) -> None:
        """Toggle 1-to-1 pass-through bypass without dropping the audio stream."""
        ...

    def update_settings(self, settings: SoundEnhancerSettings) -> None:
        """Hot-update enhancer settings without restarting the audio stream."""
        ...

    @property
    def feature_ring(self) -> BlockFeatureRing | None:
        """Optional SPSC ring buffer collecting pre/post-WDRC call metering features."""
        ...

    def set_call_trim_db(self, db: float) -> None:
        """Atomically set relative call volume trim in dB without recompiling filters."""
        ...

    def set_metering_enabled(self, enabled: bool) -> None:
        """Enable or disable per-block call level metering."""
        ...

    def list_input_devices(self) -> list[StreamDeviceInfo]:
        """Return available audio input devices."""
        ...

    def list_output_devices(self) -> list[StreamDeviceInfo]:
        """Return available stereo audio output devices."""
        ...


def _refresh_portaudio_if_possible() -> None:
    terminate = getattr(sd, "_terminate", None)
    initialize = getattr(sd, "_initialize", None)
    if callable(terminate) and callable(initialize):
        try:
            terminate()
            initialize()
        except Exception:
            pass


def _open_sd_stream(**kwargs: object) -> object:
    try:
        stream = sd.Stream(**kwargs, latency="low")
    except TypeError:
        stream = sd.Stream(**kwargs)
    stream.start()
    return stream


class SoundDeviceLiveStream:
    """Full-duplex sounddevice stream with WASAPI priority and 44.1/48 kHz adaptation."""

    def __init__(
        self,
        settings: SoundEnhancerSettings | None = None,
        *,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        sample_rate_hz: int | None = None,
        blocksize: int = DEFAULT_LIVE_BLOCKSIZE,
    ) -> None:
        self._requested_sample_rate = int(sample_rate_hz) if sample_rate_hz is not None else None
        self.sample_rate_hz = (
            self._requested_sample_rate
            if self._requested_sample_rate is not None
            else SAMPLE_RATE_HZ
        )
        self.blocksize = int(blocksize)
        self.input_device = input_device
        self.output_device = output_device
        self.output_device_name = settings.output_device_name if settings is not None else None
        self.output_hostapi = settings.output_hostapi if settings is not None else None
        self.processor = EnhancerProcessor(settings=settings, sample_rate_hz=self.sample_rate_hz)
        self.is_running = False
        self.is_bypassed = False
        self.using_fallback = False
        self.device_lost = False
        self.last_error: str | None = None
        self.active_input_name: str | None = None
        self.active_output_name: str | None = None
        self.active_hostapi_name: str | None = None
        self._last_active_output_name: str | None = None
        self._stream: object | None = None

    def list_input_devices(self) -> list[StreamDeviceInfo]:
        return [d for d in query_all_devices(sd) if d.max_input_channels > 0]

    def list_output_devices(self) -> list[StreamDeviceInfo]:
        return [d for d in query_all_devices(sd) if d.max_output_channels >= 2]

    def refresh_devices(self) -> list[StreamDeviceInfo]:
        """Re-initialize PortAudio when idle so hot-plugged BT/USB headphones appear."""
        if not self.is_running:
            _refresh_portaudio_if_possible()
        return list_physical_output_devices(query_all_devices(sd))

    def set_output_device(self, name: str | None, hostapi: str | None = None) -> None:
        if name == self.output_device_name and hostapi == self.output_hostapi:
            return
        self.output_device_name = name
        self.output_hostapi = hostapi
        self._last_active_output_name = name or self._last_active_output_name
        if self.is_running:
            was_bypassed = self.is_bypassed
            self.stop()
            if self.start():
                self.set_bypass(was_bypassed)

    def is_output_available(self, name: str | None = None) -> bool:
        if not self.is_running:
            _refresh_portaudio_if_possible()
        outputs = self.list_output_devices()
        if not outputs:
            return False
        target = name or self.output_device_name or self._last_active_output_name
        if not target:
            return bool(list_physical_output_devices(outputs))
        return match_output_device(outputs, target) is not None

    def check_health(self) -> tuple[bool, str | None]:
        """Verify stream is active and selected output endpoint still exists."""
        if not self.is_running or self._stream is None:
            return False, self.last_error
        active = bool(getattr(self._stream, "active", True))
        stopped = bool(getattr(self._stream, "stopped", False))
        out_ok = (
            self.is_output_available(self.active_output_name)
            if self.active_output_name
            else True
        )
        if active and not stopped and out_ok:
            return True, None
        lost_name = clean_device_label(
            self.active_output_name or self.output_device_name or "Наушники"
        )
        self.stop()
        self.device_lost = True
        self.last_error = f"Устройство «{lost_name}» отключено. Ожидание подключения..."
        return False, self.last_error

    def _audio_callback(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        _time_info: object,
        _status: object,
    ) -> None:
        try:
            stereo_in = _to_stereo_float32(indata, frames)
            if self.is_bypassed:
                outdata[:, :] = stereo_in
            else:
                outdata[:, :] = self.processor.process(stereo_in)
        except Exception as exc:  # pragma: no cover - defensive PortAudio guard
            outdata.fill(0.0)
            self.last_error = str(exc)

    def start(self) -> bool:
        if self.is_running:
            return True
        _refresh_portaudio_if_possible()
        devices = query_all_devices(sd)
        candidates, missing_reason = resolve_stream_candidates(
            devices,
            input_device=self.input_device,
            output_device=self.output_device,
            output_device_name=self.output_device_name,
            output_hostapi=self.output_hostapi,
        )
        if not candidates:
            self.using_fallback = True
            self.is_running = False
            if missing_reason == "output_missing":
                self.device_lost = True
                target = clean_device_label(self.output_device_name or "Наушники")
                self.last_error = f"Устройство «{target}» не подключено."
            else:
                self.device_lost = False
                self.last_error = (
                    "VB-Cable не найден (ожидается устройство 'CABLE Output' / 'VB-Audio'). "
                    "Используется безопасный режим без живого потока."
                )
            return False

        last_exc: Exception | None = None
        for in_dev, out_dev, in_channels, hostapi_name in candidates:
            in_arg = in_dev.index if isinstance(in_dev, StreamDeviceInfo) else in_dev
            out_arg = out_dev.index if isinstance(out_dev, StreamDeviceInfo) else out_dev
            for sr in select_candidate_sample_rates(in_dev, out_dev, self._requested_sample_rate):
                self.processor.reconfigure_sample_rate(sr)
                self.processor.reset()
                try:
                    stream = _open_sd_stream(
                        samplerate=sr,
                        blocksize=self.blocksize,
                        device=(in_arg, out_arg),
                        channels=(in_channels, 2),
                        dtype="float32",
                        callback=self._audio_callback,
                    )
                except Exception as exc:
                    last_exc = exc
                    continue

                self._stream = stream
                self.sample_rate_hz = sr
                self.active_input_name = (
                    in_dev.name if isinstance(in_dev, StreamDeviceInfo) else str(in_dev)
                )
                self.active_output_name = (
                    out_dev.name
                    if isinstance(out_dev, StreamDeviceInfo)
                    else (str(out_dev) if out_dev is not None else None)
                )
                if self.active_output_name:
                    self._last_active_output_name = self.active_output_name
                self.active_hostapi_name = hostapi_name or None
                self.is_running = True
                self.using_fallback = False
                self.device_lost = False
                self.last_error = None
                return True

        self._stream = None
        self.is_running = False
        self.using_fallback = True
        self.last_error = f"Не удалось запустить живой аудиопоток: {last_exc}"
        return False

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        self.is_running = False
        if stream is not None:
            try:
                stream.stop()
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    close_fn()

    @property
    def feature_ring(self) -> BlockFeatureRing:
        return self.processor.feature_ring

    def set_call_trim_db(self, db: float) -> None:
        self.processor.set_call_trim_db(db)

    def set_metering_enabled(self, enabled: bool) -> None:
        self.processor.set_metering_enabled(enabled)

    def set_bypass(self, bypassed: bool) -> None:
        flag = bool(bypassed)
        if flag:
            self.is_bypassed = True
            self.set_call_trim_db(0.0)
            self.set_metering_enabled(False)
        else:
            self.processor.reset()
            self.is_bypassed = False

    def update_settings(self, settings: SoundEnhancerSettings) -> None:
        self.processor.update_settings(settings)

    def rnnoise_status(self):
        return self.processor.rnnoise_status()
