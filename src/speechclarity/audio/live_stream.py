"""Full-duplex live audio stream routing VB-Cable input through EnhancerProcessor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import sounddevice as sd

from speechclarity.audio.level_ring import BlockFeatureRing, BlockFeatures
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.enhancer import EnhancerProcessor

DEFAULT_LIVE_BLOCKSIZE = 512
_VBCABLE_INPUT_PRIORITY = ("cable output", "vb-audio")
_VBCABLE_OUTPUT_EXCLUDE = (
    "cable input",
    "cable in",
    "vb-audio",
    "sound mapper",
    "переназначение звуковых",
    "primary sound driver",
    "первичный звуковой",
    "fxsound",
)


@dataclass(frozen=True, slots=True)
class StreamDeviceInfo:
    """Descriptor for a PortAudio input or output device."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: float
    hostapi: int = 0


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


def _query_all_devices() -> list[StreamDeviceInfo]:
    raw_devices = sd.query_devices()
    devices: list[StreamDeviceInfo] = []
    for idx, dev in enumerate(raw_devices):
        devices.append(
            StreamDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                max_input_channels=int(dev.get("max_input_channels", 0)),
                max_output_channels=int(dev.get("max_output_channels", 0)),
                default_sample_rate=float(dev.get("default_samplerate", SAMPLE_RATE_HZ)),
                hostapi=int(dev.get("hostapi", 0)),
            )
        )
    return devices


def find_vbcable_input_device(
    devices: Sequence[StreamDeviceInfo] | None = None,
) -> StreamDeviceInfo | None:
    """Find a VB-Cable capture device matching 'CABLE Output' or 'VB-Audio'."""
    catalog = list(devices) if devices is not None else _query_all_devices()
    input_devices = [d for d in catalog if d.max_input_channels > 0]
    for token in _VBCABLE_INPUT_PRIORITY:
        stereo_matches = [
            d for d in input_devices if token in d.name.lower() and d.max_input_channels >= 2
        ]
        if stereo_matches:
            return stereo_matches[0]
        any_matches = [d for d in input_devices if token in d.name.lower()]
        if any_matches:
            return any_matches[0]
    return None


def _pick_safe_output_device(
    devices: Sequence[StreamDeviceInfo],
    *,
    hostapi: int | None = None,
) -> StreamDeviceInfo | None:
    """Pick a physical stereo output device, avoiding cables, mappers, and FxSound."""
    stereo_outputs = [d for d in devices if d.max_output_channels >= 2]
    same_api = [d for d in stereo_outputs if d.hostapi == hostapi] if hostapi is not None else []
    for pool in (same_api, stereo_outputs):
        for dev in pool:
            low_name = dev.name.lower()
            if not any(token in low_name for token in _VBCABLE_OUTPUT_EXCLUDE):
                return dev
    if same_api:
        return same_api[0]
    return stereo_outputs[0] if stereo_outputs else None


def _to_stereo_float32(indata: np.ndarray, frames: int) -> np.ndarray:
    arr = np.asarray(indata, dtype=np.float32)
    if arr.ndim == 1:
        return np.column_stack((arr, arr))
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    if arr.shape[1] >= 2:
        return arr[:, :2]
    return np.zeros((frames, 2), dtype=np.float32)


class SoundDeviceLiveStream:
    """Full-duplex sounddevice stream: VB-Cable Input -> EnhancerProcessor -> Output."""

    def __init__(
        self,
        settings: SoundEnhancerSettings | None = None,
        *,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
        blocksize: int = DEFAULT_LIVE_BLOCKSIZE,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.blocksize = int(blocksize)
        self.input_device = input_device
        self.output_device = output_device
        self.processor = EnhancerProcessor(settings=settings, sample_rate_hz=self.sample_rate_hz)
        self.is_running = False
        self.is_bypassed = False
        self.using_fallback = False
        self.last_error: str | None = None
        self.active_input_name: str | None = None
        self.active_output_name: str | None = None
        self._stream: object | None = None

    def list_input_devices(self) -> list[StreamDeviceInfo]:
        return [d for d in _query_all_devices() if d.max_input_channels > 0]

    def list_output_devices(self) -> list[StreamDeviceInfo]:
        return [d for d in _query_all_devices() if d.max_output_channels >= 2]

    def _resolve_devices(self) -> tuple[int | str | None, int | str | None, int]:
        devices = _query_all_devices()
        in_channels = 2
        in_hostapi: int | None = None
        if self.input_device is not None:
            resolved_in: int | str | None = self.input_device
            if isinstance(self.input_device, int) and 0 <= self.input_device < len(devices):
                in_dev = devices[self.input_device]
                in_hostapi = in_dev.hostapi
                self.active_input_name = in_dev.name
            else:
                self.active_input_name = str(self.input_device)
        else:
            vb_dev = find_vbcable_input_device(devices)
            if vb_dev is None:
                return None, None, 0
            resolved_in = vb_dev.index
            in_channels = 2 if vb_dev.max_input_channels >= 2 else 1
            in_hostapi = vb_dev.hostapi
            self.active_input_name = vb_dev.name

        if self.output_device is not None:
            resolved_out: int | str | None = self.output_device
            if isinstance(self.output_device, int) and 0 <= self.output_device < len(devices):
                self.active_output_name = devices[self.output_device].name
            else:
                self.active_output_name = str(self.output_device)
        else:
            out_dev = _pick_safe_output_device(devices, hostapi=in_hostapi)
            resolved_out = out_dev.index if out_dev is not None else None
            self.active_output_name = out_dev.name if out_dev is not None else None
        return resolved_in, resolved_out, in_channels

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
        self.processor.reset()
        resolved_in, resolved_out, in_channels = self._resolve_devices()
        if resolved_in is None:
            self.using_fallback = True
            self.is_running = False
            self.last_error = (
                "VB-Cable не найден (ожидается устройство 'CABLE Output' / 'VB-Audio'). "
                "Используется безопасный режим без живого потока."
            )
            return False

        try:
            stream = sd.Stream(
                samplerate=self.sample_rate_hz,
                blocksize=self.blocksize,
                device=(resolved_in, resolved_out),
                channels=(in_channels, 2),
                dtype="float32",
                callback=self._audio_callback,
            )
            stream.start()
        except Exception as exc:
            self._stream = None
            self.is_running = False
            self.using_fallback = True
            self.last_error = f"Не удалось запустить живой аудиопоток: {exc}"
            return False

        self._stream = stream
        self.is_running = True
        self.using_fallback = False
        self.last_error = None
        return True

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


class FakeLiveStream:
    """In-memory LiveAudioStream test double supporting chunk processing and fallback."""

    def __init__(
        self,
        settings: SoundEnhancerSettings | None = None,
        *,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
        simulate_vbcable_missing: bool = False,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.simulate_vbcable_missing = simulate_vbcable_missing
        self.processor = EnhancerProcessor(settings=settings, sample_rate_hz=self.sample_rate_hz)
        self.is_running = False
        self.is_bypassed = False
        self.using_fallback = False
        self.last_error: str | None = None
        self.start_calls = 0
        self.stop_calls = 0
        self.settings_history: list[SoundEnhancerSettings] = []
        self.bypass_history: list[bool] = []

    def list_input_devices(self) -> list[StreamDeviceInfo]:
        if self.simulate_vbcable_missing:
            return []
        return [
            StreamDeviceInfo(
                index=0,
                name="CABLE Output (VB-Audio Virtual Cable)",
                max_input_channels=2,
                max_output_channels=0,
                default_sample_rate=float(self.sample_rate_hz),
            )
        ]

    def list_output_devices(self) -> list[StreamDeviceInfo]:
        return [
            StreamDeviceInfo(
                index=1,
                name="Fake Headphones",
                max_input_channels=0,
                max_output_channels=2,
                default_sample_rate=float(self.sample_rate_hz),
            )
        ]

    def start(self) -> bool:
        self.start_calls += 1
        if self.simulate_vbcable_missing:
            self.is_running = False
            self.using_fallback = True
            self.last_error = "VB-Cable not found (simulated)."
            return False
        self.processor.reset()
        self.is_running = True
        self.using_fallback = False
        self.last_error = None
        return True

    def stop(self) -> None:
        self.stop_calls += 1
        self.is_running = False

    @property
    def feature_ring(self) -> BlockFeatureRing:
        return self.processor.feature_ring

    def set_call_trim_db(self, db: float) -> None:
        self.processor.set_call_trim_db(db)

    def set_metering_enabled(self, enabled: bool) -> None:
        self.processor.set_metering_enabled(enabled)

    def inject_feature(
        self,
        pre_energy: float,
        speech_band_energy: float,
        post_energy: float,
        post_peak: float,
        dt_sec: float,
    ) -> None:
        """Inject one synthetic metering frame into the feature ring for tests."""
        self.processor.feature_ring.push(
            pre_energy, speech_band_energy, post_energy, post_peak, dt_sec
        )

    def inject_features(self, frames: BlockFeatures) -> None:
        """Inject a batch of synthetic metering frames into the feature ring for tests."""
        ring = self.processor.feature_ring
        for i in range(len(frames)):
            ring.push(
                float(frames.pre_energy[i]),
                float(frames.speech_band_energy[i]),
                float(frames.post_energy[i]),
                float(frames.post_peak[i]),
                float(frames.dt_sec[i]),
            )

    def set_bypass(self, bypassed: bool) -> None:
        self.is_bypassed = bool(bypassed)
        self.bypass_history.append(self.is_bypassed)
        if self.is_bypassed:
            self.set_call_trim_db(0.0)
            self.set_metering_enabled(False)
        else:
            self.processor.reset()

    def update_settings(self, settings: SoundEnhancerSettings) -> None:
        self.settings_history.append(settings.model_copy(deep=True))
        self.processor.update_settings(settings)

    def process_chunk(self, indata: np.ndarray) -> np.ndarray:
        """Pass a test chunk through the enhancer processor (or 1-to-1 if bypassed)."""
        if self.is_bypassed:
            return _to_stereo_float32(indata, int(np.asarray(indata).shape[0]))
        return self.processor.process(indata)
