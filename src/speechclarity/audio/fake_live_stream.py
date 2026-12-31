"""In-memory FakeLiveStream test double extracted from live_stream.py."""

from __future__ import annotations

import numpy as np

from speechclarity.audio.devices import StreamDeviceInfo, clean_device_label
from speechclarity.audio.level_ring import BlockFeatureRing, BlockFeatures
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.enhancer import EnhancerProcessor


def _to_stereo_float32(indata: np.ndarray, frames: int) -> np.ndarray:
    arr = np.asarray(indata, dtype=np.float32)
    if arr.ndim == 1:
        return np.column_stack((arr, arr))
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    if arr.shape[1] >= 2:
        return arr[:, :2]
    return np.zeros((frames, 2), dtype=np.float32)


class FakeLiveStream:
    """In-memory LiveAudioStream test double supporting chunk processing and watchdog tests."""

    def __init__(
        self,
        settings: SoundEnhancerSettings | None = None,
        *,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
        simulate_vbcable_missing: bool = False,
        simulate_output_missing: bool = False,
        simulate_stream_dead: bool = False,
        output_devices: list[StreamDeviceInfo] | None = None,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.simulate_vbcable_missing = simulate_vbcable_missing
        self.simulate_output_missing = simulate_output_missing
        self.simulate_stream_dead = simulate_stream_dead
        self._custom_outputs = list(output_devices) if output_devices is not None else None
        self.processor = EnhancerProcessor(settings=settings, sample_rate_hz=self.sample_rate_hz)
        self.output_device_name = settings.output_device_name if settings is not None else None
        self.output_hostapi = settings.output_hostapi if settings is not None else None
        self.is_running = False
        self.is_bypassed = False
        self.using_fallback = False
        self.device_lost = False
        self.last_error: str | None = None
        self.active_input_name: str | None = None
        self.active_output_name: str | None = None
        self.active_hostapi_name: str | None = None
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
                hostapi=0,
                hostapi_name="Windows WASAPI",
            )
        ]

    def list_output_devices(self) -> list[StreamDeviceInfo]:
        if self.simulate_output_missing:
            return []
        if self._custom_outputs is not None:
            return list(self._custom_outputs)
        return [
            StreamDeviceInfo(
                index=1,
                name="Fake Headphones",
                max_input_channels=0,
                max_output_channels=2,
                default_sample_rate=float(self.sample_rate_hz),
                hostapi=0,
                hostapi_name="Windows WASAPI",
            )
        ]

    def set_output_device(self, name: str | None, hostapi: str | None = None) -> None:
        self.output_device_name = name
        self.output_hostapi = hostapi
        if self.is_running:
            was_bypassed = self.is_bypassed
            self.stop()
            if self.start():
                self.set_bypass(was_bypassed)

    def is_output_available(self, name: str | None = None) -> bool:
        outputs = self.list_output_devices()
        if not outputs:
            return False
        target = name or self.output_device_name or self.active_output_name
        if not target:
            return True
        needle = clean_device_label(target).lower()
        return any(
            d.name.lower() == target.lower() or clean_device_label(d.name).lower() == needle
            for d in outputs
        )

    def check_health(self) -> tuple[bool, str | None]:
        if not self.is_running:
            return False, self.last_error
        if self.simulate_stream_dead or not self.is_output_available(self.active_output_name):
            self.is_running = False
            self.device_lost = True
            target = clean_device_label(
                self.active_output_name or self.output_device_name or "Наушники"
            )
            self.last_error = f"Устройство «{target}» отключено. Ожидание подключения..."
            return False, self.last_error
        return True, None

    def start(self) -> bool:
        self.start_calls += 1
        if self.simulate_vbcable_missing:
            self.is_running = False
            self.using_fallback = True
            self.device_lost = False
            self.last_error = "VB-Cable not found (simulated)."
            return False
        if self.simulate_output_missing or (
            self.output_device_name and not self.is_output_available(self.output_device_name)
        ):
            self.is_running = False
            self.using_fallback = True
            self.device_lost = True
            target = clean_device_label(self.output_device_name or "Наушники")
            self.last_error = f"Устройство «{target}» не подключено."
            return False
        self.processor.reset()
        self.is_running = True
        self.using_fallback = False
        self.device_lost = False
        self.last_error = None
        if self.active_input_name is None:
            self.active_input_name = "CABLE Output (VB-Audio Virtual Cable)"
        if self.output_device_name:
            self.active_output_name = self.output_device_name
        elif self.active_output_name is None:
            outputs = self.list_output_devices()
            self.active_output_name = outputs[0].name if outputs else "Fake Headphones"
        self.active_hostapi_name = self.output_hostapi or "Windows WASAPI"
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

    def rnnoise_status(self):
        return self.processor.rnnoise_status()

    def process_chunk(self, indata: np.ndarray) -> np.ndarray:
        """Pass a test chunk through the enhancer processor (or 1-to-1 if bypassed)."""
        if self.is_bypassed:
            return _to_stereo_float32(indata, int(np.asarray(indata).shape[0]))
        return self.processor.process(indata)
