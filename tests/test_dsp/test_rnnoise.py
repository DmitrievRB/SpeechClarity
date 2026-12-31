"""Unit tests for optional RNNoise denoising, CPU guard, and safe fallback."""

from __future__ import annotations

import numpy as np
import pytest

from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.enhancer import EnhancerProcessor
from speechclarity.dsp.rnnoise import (
    CPU_OVERLOAD_CONSECUTIVE_LIMIT,
    RNNOISE_FRAME_SIZE,
    StreamingRnnoiseProcessor,
)


class _FakeRnnoiseBackend:
    name = "fake-rnnoise"

    def __init__(self, gain: float = 0.25) -> None:
        self.gain = gain
        self.frames_processed = 0
        self.reset_calls = 0
        self.closed = False

    def process_frame(self, frame_pcm_f32: np.ndarray) -> tuple[np.ndarray, float]:
        assert frame_pcm_f32.shape == (RNNOISE_FRAME_SIZE,)
        self.frames_processed += 1
        return (frame_pcm_f32 * self.gain).astype(np.float32), 0.85

    def reset(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        self.closed = True


def test_rnnoise_safe_fallback_when_library_missing() -> None:
    proc = EnhancerProcessor(
        settings=SoundEnhancerSettings(enabled=True, rnnoise_enabled=True),
        sample_rate_hz=48000,
        rnnoise_factory=lambda: None,
    )
    status = proc.rnnoise_status()
    assert status.available is False
    assert status.enabled is True
    assert status.active is False
    assert "не найдена" in status.reason.lower()

    rng = np.random.default_rng(42)
    stereo = (rng.standard_normal((1024, 2)) * 0.1).astype(np.float32)
    out = proc.process(stereo)
    assert out.shape == stereo.shape
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0


def test_rnnoise_processes_arbitrary_chunks_and_respects_sample_rate() -> None:
    backends: list[_FakeRnnoiseBackend] = []

    def _make() -> _FakeRnnoiseBackend:
        b = _FakeRnnoiseBackend(gain=0.2)
        backends.append(b)
        return b

    proc = EnhancerProcessor(
        settings=SoundEnhancerSettings(enabled=True, rnnoise_enabled=True),
        sample_rate_hz=48000,
        rnnoise_factory=_make,
    )
    st = proc.rnnoise_status()
    assert st.available is True
    assert st.active is True
    assert len(backends) == 2

    # 1200 samples > 480 latency so denoised output has arrived
    chunk = np.full((1200, 2), 0.4, dtype=np.float32)
    out = proc.process(chunk)
    assert out.shape == (1200, 2)
    assert float(np.max(np.abs(out))) <= 1.0
    # After initial 480-sample lookahead, signal should be attenuated by backend gain (0.2)
    assert np.mean(np.abs(out[600:])) < 0.15
    assert backends[0].frames_processed >= 2
    assert backends[1].frames_processed >= 2

    # At 44100 Hz RNNoise cleanly falls back to pass-through with honest reason
    proc.reconfigure_sample_rate(44100)
    st_44 = proc.rnnoise_status()
    assert st_44.available is True
    assert st_44.active is False
    assert "48000" in st_44.reason


def test_rnnoise_cpu_budget_guard_auto_disables_above_5_percent() -> None:
    now = [0.0]
    calls = [0]

    def _clock() -> float:
        return now[0]

    class _SlowBackend(_FakeRnnoiseBackend):
        def process_frame(self, frame_pcm_f32: np.ndarray) -> tuple[np.ndarray, float]:
            calls[0] += 1
            # Simulate 2 ms wall time per 10 ms frame = 20% CPU (> 5% budget).
            now[0] += 0.002
            return super().process_frame(frame_pcm_f32)

    rn = StreamingRnnoiseProcessor(
        sample_rate_hz=48000,
        max_cpu_fraction=0.05,
        backend_factory=_SlowBackend,
        clock=_clock,
    )
    chunk = np.full((480, 2), 0.25, dtype=np.float64)
    for _ in range(CPU_OVERLOAD_CONSECUTIVE_LIMIT + 3):
        rn.process(chunk, enabled=True, is_mono=False)

    status = rn.status(enabled=True)
    assert status.cpu_overloaded is True
    assert status.active is False
    assert status.cpu_pct > 5.0
    assert "5% cpu" in status.reason.lower()

    calls_before = calls[0]
    passed = rn.process(chunk, enabled=True, is_mono=False)
    assert calls[0] == calls_before
    assert np.allclose(passed, chunk)

    # Reset clears overload flag (e.g. if user re-toggles or resets stream).
    rn.reset()
    assert rn.status(enabled=True).cpu_overloaded is False
    assert pytest.approx(rn.status(enabled=True).cpu_pct) == 0.0
