"""Unit tests for LiveAudioStream, VB-Cable detection, and fallback safety."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from speechclarity.audio import (
    FakeLiveStream,
    LiveAudioStream,
    SoundDeviceLiveStream,
    StreamDeviceInfo,
    find_vbcable_input_device,
)
from speechclarity.audio import live_stream as live_module
from speechclarity.config import SAMPLE_RATE_HZ
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp import compute_rms


class _FakeSDStream:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def _sine_stereo(freq_hz: float, frames: int, amp: float = 0.15) -> np.ndarray:
    t = np.arange(frames, dtype=np.float64) / SAMPLE_RATE_HZ
    wave = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    return np.column_stack((wave, wave))


def test_find_vbcable_input_device_prioritizes_cable_output_and_ignores_output_only() -> None:
    devices = [
        StreamDeviceInfo(0, "Microphone (USB)", 2, 0, 48000.0),
        StreamDeviceInfo(1, "CABLE Input (VB-Audio Virtual Cable)", 0, 2, 48000.0),
        StreamDeviceInfo(2, "VB-Audio Secondary", 2, 0, 48000.0),
        StreamDeviceInfo(3, "CABLE Output (VB-Audio Virtual Cable)", 2, 0, 48000.0),
    ]
    found = find_vbcable_input_device(devices)
    assert found is not None
    assert found.index == 3

    only_vb = [d for d in devices if d.index != 3]
    found_vb = find_vbcable_input_device(only_vb)
    assert found_vb is not None
    assert found_vb.index == 2

    no_cable = [devices[0], devices[1]]
    assert find_vbcable_input_device(no_cable) is None


def test_sounddevice_live_stream_runs_and_hot_updates_without_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeSDStream] = []
    fake_devices = [
        {
            "name": "CABLE Input (VB-Audio Virtual Cable)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        },
        {
            "name": "CABLE Output (VB-Audio Virtual Cable)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Walker WBT-83",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        },
    ]

    def _make_stream(**kwargs: object) -> _FakeSDStream:
        obj = _FakeSDStream(**kwargs)
        created.append(obj)
        return obj

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(query_devices=lambda: fake_devices, Stream=_make_stream),
    )

    stream = SoundDeviceLiveStream(
        SoundEnhancerSettings(enabled=True, volume_db=0.0),
        sample_rate_hz=SAMPLE_RATE_HZ,
        blocksize=2048,
    )
    assert isinstance(stream, LiveAudioStream)
    assert stream.start() is True
    assert stream.is_running is True
    assert stream.using_fallback is False
    assert len(created) == 1
    assert created[0].kwargs["device"] == (1, 2)  # Avoids routing output back to CABLE Input

    indata = _sine_stereo(1000.0, 2048, amp=0.15)
    out_before = np.zeros_like(indata)
    created[0].callback(indata, out_before, 2048, None, None)

    stream.update_settings(SoundEnhancerSettings(enabled=True, volume_db=6.0))
    assert len(created) == 1  # No restart!
    assert created[0].stopped is False

    out_after = np.zeros_like(indata)
    created[0].callback(indata, out_after, 2048, None, None)
    assert compute_rms(out_after) > compute_rms(out_before) * 1.8
    assert float(np.max(np.abs(out_after))) <= 1.0

    stream.stop()
    assert stream.is_running is False
    assert created[0].stopped is True
    assert created[0].closed is True


def test_sounddevice_live_stream_falls_back_safely_when_vbcable_missing_or_open_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream_called = False

    def _fail_if_called(**kwargs: object) -> None:
        nonlocal stream_called
        stream_called = True
        raise RuntimeError("Should not open physical microphone")

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(
            query_devices=lambda: [
                {
                    "name": "Microphone (WALKER WBT-83)",
                    "max_input_channels": 2,
                    "max_output_channels": 0,
                    "default_samplerate": 48000.0,
                },
                {
                    "name": "Speakers (WALKER WBT-83)",
                    "max_input_channels": 0,
                    "max_output_channels": 2,
                    "default_samplerate": 48000.0,
                },
            ],
            Stream=_fail_if_called,
        ),
    )

    stream = SoundDeviceLiveStream()
    assert stream.start() is False
    assert stream.is_running is False
    assert stream.using_fallback is True
    assert stream.last_error is not None and "VB-Cable" in stream.last_error
    assert stream_called is False

    def _raise_on_open(**kwargs: object) -> None:
        raise RuntimeError("PortAudio busy")

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(
            query_devices=lambda: [
                {
                    "name": "CABLE Output (VB-Audio Virtual Cable)",
                    "max_input_channels": 1,
                    "max_output_channels": 0,
                    "default_samplerate": 48000.0,
                },
            ],
            Stream=_raise_on_open,
        ),
    )
    failing_stream = SoundDeviceLiveStream()
    assert failing_stream.start() is False
    assert failing_stream.using_fallback is True
    assert failing_stream.last_error is not None and "PortAudio busy" in failing_stream.last_error


def test_fake_live_stream_hot_update_and_simulated_fallback() -> None:
    fake = FakeLiveStream(SoundEnhancerSettings(enabled=True, volume_db=0.0))
    assert isinstance(fake, LiveAudioStream)
    assert fake.start() is True
    assert fake.start_calls == 1

    indata = _sine_stereo(2000.0, 1024, amp=0.1)
    before = fake.process_chunk(indata)
    fake.update_settings(SoundEnhancerSettings(enabled=True, volume_db=6.0))
    after = fake.process_chunk(indata)
    assert fake.start_calls == 1
    assert len(fake.settings_history) == 1
    assert compute_rms(after) > compute_rms(before) * 1.8
    fake.stop()
    assert fake.stop_calls == 1

    missing = FakeLiveStream(simulate_vbcable_missing=True)
    assert missing.start() is False
    assert missing.using_fallback is True
    assert missing.list_input_devices() == []


def test_pick_safe_output_avoids_windows_mappers_vbcable_and_fxsound_same_hostapi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeSDStream] = []
    fake_devices = [
        {
            "name": "Переназначение звуковых устр. - Input",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "Микрофон (WALKER WBT-83)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "CABLE Output (VB-Audio Virtual ",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "Переназначение звуковых устр. - Output",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "CABLE Input (VB-Audio Virtual C",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "CABLE In 16ch (VB-Audio Virtual",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "Динамики (WALKER WBT-83)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "FxSound Speakers (FxSound Audio",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "Первичный звуковой драйвер",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 1,
        },
        {
            "name": "Sound Mapper - Output",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 1,
        },
        {
            "name": "Динамики (WALKER WBT-83)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 1,
        },
    ]

    def _make_stream(**kwargs: object) -> _FakeSDStream:
        obj = _FakeSDStream(**kwargs)
        created.append(obj)
        return obj

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(query_devices=lambda: fake_devices, Stream=_make_stream),
    )

    stream = SoundDeviceLiveStream(SoundEnhancerSettings(enabled=True))
    assert stream.start() is True
    assert len(created) == 1
    assert created[0].kwargs["device"] == (2, 6)
    assert stream.active_output_name == "Динамики (WALKER WBT-83)"


def test_live_stream_bypass_passthrough_fake_and_sounddevice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loud_settings = SoundEnhancerSettings(
        enabled=True, clarity=10.0, dynamic_boost=10.0, volume_db=12.0
    )
    indata = _sine_stereo(1500.0, 2048, amp=0.1)

    fake = FakeLiveStream(loud_settings)
    assert fake.is_bypassed is False
    fake.set_bypass(True)
    assert fake.is_bypassed is True
    bypassed = fake.process_chunk(indata)
    np.testing.assert_allclose(bypassed, indata, atol=1e-6)

    fake.set_bypass(False)
    assert fake.is_bypassed is False
    assert fake.bypass_history == [True, False]
    processed = fake.process_chunk(indata)
    assert compute_rms(processed) > compute_rms(indata) * 1.5

    created: list[_FakeSDStream] = []
    fake_devices = [
        {
            "name": "CABLE Output (VB-Audio Virtual Cable)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Walker WBT-83",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        },
    ]

    def _make_stream(**kwargs: object) -> _FakeSDStream:
        obj = _FakeSDStream(**kwargs)
        created.append(obj)
        return obj

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(query_devices=lambda: fake_devices, Stream=_make_stream),
    )

    stream = SoundDeviceLiveStream(loud_settings, sample_rate_hz=SAMPLE_RATE_HZ, blocksize=2048)
    assert stream.start() is True
    stream.set_bypass(True)
    out_bypass = np.zeros_like(indata)
    created[0].callback(indata, out_bypass, 2048, None, None)
    np.testing.assert_allclose(out_bypass, indata, atol=1e-6)

    stream.set_bypass(False)
    out_active = np.zeros_like(indata)
    created[0].callback(indata, out_active, 2048, None, None)
    assert compute_rms(out_active) > compute_rms(indata) * 1.5
    stream.stop()


def test_live_stream_call_trim_metering_bypass_reset_and_fake_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from speechclarity.audio.level_ring import BlockFeatures

    fake = FakeLiveStream(SoundEnhancerSettings(enabled=True, volume_db=0.0))
    fake.set_call_trim_db(4.5)
    fake.set_metering_enabled(True)
    assert fake.processor.call_trim_db == pytest.approx(4.5)
    assert fake.processor.metering_enabled is True
    assert fake.feature_ring is fake.processor.feature_ring

    cursor = fake.feature_ring.write_index
    fake.inject_feature(0.01, 0.005, 0.01, 0.2, 0.01)
    fake.inject_features(
        BlockFeatures(
            pre_energy=np.array([0.02, 0.03], dtype=np.float32),
            speech_band_energy=np.array([0.01, 0.015], dtype=np.float32),
            post_energy=np.array([0.02, 0.03], dtype=np.float32),
            post_peak=np.array([0.25, 0.3], dtype=np.float32),
            dt_sec=np.array([0.01, 0.01], dtype=np.float32),
        )
    )
    batch, _, overrun = fake.feature_ring.read_since(cursor)
    assert overrun is False
    assert len(batch) == 3

    fake.set_bypass(True)
    assert fake.processor.call_trim_db == pytest.approx(0.0)
    assert fake.processor.metering_enabled is False

    fake_devices = [
        {
            "name": "CABLE Output (VB-Audio Virtual Cable)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Walker WBT-83",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        },
    ]
    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(
            query_devices=lambda: fake_devices,
            Stream=lambda **kw: _FakeSDStream(**kw),
        ),
    )
    real = SoundDeviceLiveStream(SoundEnhancerSettings(enabled=True))
    real.set_call_trim_db(-3.0)
    real.set_metering_enabled(True)
    assert real.processor.call_trim_db == pytest.approx(-3.0)
    assert real.processor.metering_enabled is True
    real.set_bypass(True)
    assert real.processor.call_trim_db == pytest.approx(0.0)
    assert real.processor.metering_enabled is False


def test_sounddevice_set_bypass_false_resets_processor_before_clearing_flag() -> None:
    stream = SoundDeviceLiveStream(SoundEnhancerSettings(enabled=True))
    stream.set_bypass(True)
    observed_bypass_during_reset: list[bool] = []
    original_reset = stream.processor.reset

    def _spy_reset() -> None:
        observed_bypass_during_reset.append(stream.is_bypassed)
        original_reset()

    stream.processor.reset = _spy_reset  # type: ignore[method-assign]
    stream.set_bypass(False)

    assert observed_bypass_during_reset == [True]
    assert stream.is_bypassed is False


def test_wasapi_priority_low_latency_fallback_and_sample_rate_autodetect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from speechclarity.audio.fake_live_stream import FakeLiveStream as DirectFake

    assert DirectFake is FakeLiveStream

    hostapis = [
        {"name": "MME"},
        {"name": "Windows DirectSound"},
        {"name": "Windows WASAPI"},
    ]
    devices = [
        # MME devices (indices 0, 1)
        {
            "name": "CABLE Output (VB-Audio Virtual Cable)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "Наушники (BT-500)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 44100.0,
            "hostapi": 0,
        },
        # DirectSound devices (indices 2, 3)
        {
            "name": "CABLE Output (VB-Audio Virtual Cable)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
            "hostapi": 1,
        },
        {
            "name": "Наушники (BT-500)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 44100.0,
            "hostapi": 1,
        },
        # WASAPI devices (indices 4, 5)
        {
            "name": "CABLE Output (VB-Audio Virtual Cable)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
            "hostapi": 2,
        },
        {
            "name": "Наушники (BT-500)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 44100.0,
            "hostapi": 2,
        },
    ]

    attempts: list[dict[str, object]] = []

    class _MockStream(_FakeSDStream):
        active = True

    def _stream_prefer_wasapi(**kwargs: object) -> _MockStream:
        attempts.append(dict(kwargs))
        return _MockStream(**kwargs)

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(
            query_hostapis=lambda: hostapis,
            query_devices=lambda: devices,
            Stream=_stream_prefer_wasapi,
        ),
    )

    # Auto-detects WASAPI + 44100 Hz from output device and requests latency="low".
    stream = SoundDeviceLiveStream(SoundEnhancerSettings(enabled=True))
    assert stream.start() is True
    assert attempts[0]["device"] == (4, 5)
    assert attempts[0]["samplerate"] == 44100
    assert attempts[0]["latency"] == "low"
    assert stream.sample_rate_hz == 44100
    assert stream.processor.sample_rate_hz == 44100
    assert stream.active_hostapi_name == "Windows WASAPI"
    stream.stop()

    # Fallback from WASAPI to DirectSound when WASAPI Stream() raises.
    attempts.clear()

    def _stream_fail_wasapi(**kwargs: object) -> _MockStream:
        attempts.append(dict(kwargs))
        if kwargs["device"] == (4, 5):
            raise RuntimeError("WASAPI exclusive/busy")
        return _MockStream(**kwargs)

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(
            query_hostapis=lambda: hostapis,
            query_devices=lambda: devices,
            Stream=_stream_fail_wasapi,
        ),
    )
    fb_stream = SoundDeviceLiveStream(SoundEnhancerSettings(enabled=True))
    assert fb_stream.start() is True
    assert fb_stream.active_hostapi_name == "Windows DirectSound"
    assert attempts[-1]["device"] == (2, 3)
    fb_stream.stop()


def test_sounddevice_live_stream_check_health_detects_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    devices = [
        {
            "name": "CABLE Output (VB-Audio Virtual Cable)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
        {
            "name": "Наушники (BT-500)",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 0,
        },
    ]

    class _DroppingStream(_FakeSDStream):
        active = True

    created: list[_DroppingStream] = []

    def _make(**kwargs: object) -> _DroppingStream:
        obj = _DroppingStream(**kwargs)
        created.append(obj)
        return obj

    monkeypatch.setattr(
        live_module,
        "sd",
        SimpleNamespace(
            query_hostapis=lambda: [{"name": "Windows WASAPI"}],
            query_devices=lambda: list(devices),
            Stream=_make,
        ),
    )
    stream = SoundDeviceLiveStream(
        SoundEnhancerSettings(enabled=True, output_device_name="Наушники (BT-500)")
    )
    assert stream.start() is True
    assert stream.check_health() == (True, None)

    # Simulate BT disconnect: device vanishes from query_devices and stream becomes inactive.
    created[0].active = False
    devices.pop()
    healthy, msg = stream.check_health()
    assert healthy is False
    assert stream.is_running is False
    assert stream.device_lost is True
    assert msg is not None and "BT-500" in msg


