"""Unit tests for AudioBackend protocol, FakeAudioBackend, and SoundDeviceBackend."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from speechclarity.audio import (
    AudioBackend,
    FakeAudioBackend,
    SoundDeviceBackend,
    validate_stereo_buffer,
)
from speechclarity.audio import sounddevice_backend as sd_module
from speechclarity.config import SAMPLE_RATE_HZ


def test_fake_audio_backend_records_playback_and_conforms_to_protocol() -> None:
    backend = FakeAudioBackend(sample_rate_hz=SAMPLE_RATE_HZ)
    assert isinstance(backend, AudioBackend)

    buf = np.zeros((4800, 2), dtype=np.float32)
    buf[:, 0] = 0.25
    backend.play(buf, blocking=False)

    assert backend.is_playing is True
    assert len(backend.played) == 1
    played = backend.played[0]
    assert played.sample_rate_hz == SAMPLE_RATE_HZ
    assert played.blocking is False
    assert played.peak_left == pytest.approx(0.25)
    assert played.peak_right == 0.0
    assert played.duration_sec == pytest.approx(0.1)

    backend.stop()
    assert backend.is_playing is False
    assert backend.stop_calls == 1

    devices = backend.list_output_devices()
    assert len(devices) == 1
    assert devices[0].max_output_channels == 2

    backend.clear()
    assert backend.played == []
    assert backend.stop_calls == 0


@pytest.mark.parametrize(
    ("bad_audio", "sample_rate"),
    [
        (np.zeros((100,), dtype=np.float32), SAMPLE_RATE_HZ),
        (np.zeros((100, 1), dtype=np.float32), SAMPLE_RATE_HZ),
        (np.zeros((100, 3), dtype=np.float32), SAMPLE_RATE_HZ),
        (np.full((100, 2), 1.05, dtype=np.float32), SAMPLE_RATE_HZ),
        (np.array([[np.nan, 0.0]], dtype=np.float32), SAMPLE_RATE_HZ),
        (np.array([[np.inf, 0.0]], dtype=np.float32), SAMPLE_RATE_HZ),
        (np.zeros((100, 2), dtype=np.float32), 0),
    ],
)
def test_validate_stereo_buffer_rejects_invalid_inputs(
    bad_audio: np.ndarray,
    sample_rate: int,
) -> None:
    with pytest.raises(ValueError):
        validate_stereo_buffer(bad_audio, sample_rate)


def test_sounddevice_backend_delegates_to_sounddevice(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, object]] = []

    def _fake_play(data: np.ndarray, samplerate: int, device: object) -> None:
        calls.append(("play", (data.shape, samplerate, device)))

    fake_sd = SimpleNamespace(
        play=_fake_play,
        wait=lambda: calls.append(("wait", None)),
        stop=lambda: calls.append(("stop", None)),
        query_devices=lambda: [
            {"name": "Mic Mono", "max_output_channels": 0, "default_samplerate": 48000.0},
            {"name": "Walker WBT-83", "max_output_channels": 2, "default_samplerate": 48000.0},
        ],
    )
    monkeypatch.setattr(sd_module, "sd", fake_sd)

    backend = SoundDeviceBackend(device="Walker WBT-83")
    assert isinstance(backend, AudioBackend)

    devices = backend.list_output_devices()
    assert len(devices) == 1
    assert devices[0].name == "Walker WBT-83"

    buf = np.zeros((2400, 2), dtype=np.float32)
    backend.play(buf, blocking=True)
    backend.stop()

    assert calls == [
        ("play", ((2400, 2), SAMPLE_RATE_HZ, "Walker WBT-83")),
        ("wait", None),
        ("stop", None),
    ]
