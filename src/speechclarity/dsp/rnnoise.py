"""Optional RNNoise speech denoising with strict <5% CPU guard and safe fallback."""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from speechclarity.config import PROJECT_ROOT, SAMPLE_RATE_HZ

RNNOISE_FRAME_SIZE = 480
RNNOISE_SAMPLE_RATE_HZ = 48000
DEFAULT_MAX_CPU_FRACTION = 0.05
CPU_OVERLOAD_CONSECUTIVE_LIMIT = 15
_PCM16_SCALE = 32768.0


@dataclass(frozen=True, slots=True)
class RnnoiseStatus:
    """Honest runtime status of optional RNNoise denoising."""

    available: bool
    enabled: bool
    active: bool
    cpu_pct: float
    cpu_overloaded: bool
    backend_name: str | None
    reason: str


@runtime_checkable
class RnnoiseBackend(Protocol):
    """Minimal frame-by-frame RNNoise backend interface (480 float32 PCM samples @ 48 kHz)."""

    name: str

    def process_frame(self, frame_pcm_f32: np.ndarray) -> tuple[np.ndarray, float]: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


class _CtypesRnnoiseBackend:
    """ctypes wrapper around native RNNoise C ABI (`rnnoise_create`/`process_frame`/`destroy`)."""

    def __init__(self, lib_path: str) -> None:
        lib = ctypes.CDLL(lib_path)
        lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        lib.rnnoise_create.restype = ctypes.c_void_p
        lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        lib.rnnoise_destroy.restype = None
        lib.rnnoise_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.rnnoise_process_frame.restype = ctypes.c_float
        self._lib = lib
        self._state = lib.rnnoise_create(None)
        if not self._state:
            raise RuntimeError("rnnoise_create returned NULL")
        self.name = Path(lib_path).name
        self._out_buf = (ctypes.c_float * RNNOISE_FRAME_SIZE)()
        self._in_buf = (ctypes.c_float * RNNOISE_FRAME_SIZE)()

    def process_frame(self, frame_pcm_f32: np.ndarray) -> tuple[np.ndarray, float]:
        if not self._state:
            return frame_pcm_f32, 0.0
        arr = np.ascontiguousarray(frame_pcm_f32, dtype=np.float32)
        ctypes.memmove(self._in_buf, arr.ctypes.data, RNNOISE_FRAME_SIZE * 4)
        vad = float(self._lib.rnnoise_process_frame(self._state, self._out_buf, self._in_buf))
        out = np.ctypeslib.as_array(self._out_buf).copy()
        return out, vad

    def reset(self) -> None:
        if self._state:
            self._lib.rnnoise_destroy(self._state)
            self._state = self._lib.rnnoise_create(None)

    def close(self) -> None:
        if self._state:
            self._lib.rnnoise_destroy(self._state)
            self._state = None


class _PyrnnoiseBackend:
    """Adapter for optional `pyrnnoise` Python package when installed."""

    def __init__(self) -> None:
        mod = importlib.import_module("pyrnnoise")
        cls = mod.RNNoise
        self._denoiser = cls(sample_rate=RNNOISE_SAMPLE_RATE_HZ)
        self.name = "pyrnnoise"

    def process_frame(self, frame_pcm_f32: np.ndarray) -> tuple[np.ndarray, float]:
        arr = np.asarray(frame_pcm_f32, dtype=np.float32)
        fn = getattr(self._denoiser, "denoise_frame", None) or getattr(
            self._denoiser, "process_frame", None
        )
        if callable(fn):
            res = fn(arr)
            if isinstance(res, tuple) and len(res) >= 2:
                return np.asarray(res[1], dtype=np.float32), float(res[0])
            return np.asarray(res, dtype=np.float32), 1.0
        raise RuntimeError("Unsupported pyrnnoise API")

    def reset(self) -> None:
        reset_fn = getattr(self._denoiser, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def close(self) -> None:
        close_fn = getattr(self._denoiser, "close", None)
        if callable(close_fn):
            close_fn()


def _candidate_library_paths() -> list[str]:
    candidates: list[str] = []
    env_lib = os.environ.get("SPEECHCLARITY_RNNOISE_LIB", "").strip()
    if env_lib:
        candidates.append(env_lib)
    names = (
        "rnnoise.dll",
        "librnnoise.dll",
        "librnnoise-0.dll",
        "librnnoise.so",
        "librnnoise.dylib",
    )
    dirs = (PROJECT_ROOT / "assets", PROJECT_ROOT, Path(__file__).resolve().parent)
    for directory in dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                candidates.append(str(candidate))
    found = ctypes.util.find_library("rnnoise")
    if found:
        candidates.append(found)
    return candidates


def create_default_rnnoise_backend() -> RnnoiseBackend | None:
    """Try loading `pyrnnoise` or native RNNoise shared library; return None on failure."""
    try:
        return _PyrnnoiseBackend()
    except Exception:
        pass
    for path in _candidate_library_paths():
        try:
            return _CtypesRnnoiseBackend(path)
        except Exception:
            continue
    return None


class _ChannelFifo:
    """Fixed-latency (480-sample) FIFO pairing arbitrary chunks with 480-sample frames."""

    def __init__(self, backend: RnnoiseBackend) -> None:
        self.backend = backend
        self._in_buf: deque[float] = deque()
        self._out_buf: deque[float] = deque([0.0] * RNNOISE_FRAME_SIZE)

    def reset(self) -> None:
        self._in_buf.clear()
        self._out_buf.clear()
        self._out_buf.extend([0.0] * RNNOISE_FRAME_SIZE)
        self.backend.reset()

    def process_chunk(self, samples: np.ndarray) -> tuple[np.ndarray, int]:
        n = int(samples.shape[0])
        if n == 0:
            return samples, 0
        self._in_buf.extend(float(x) for x in samples)
        frames_run = 0
        while len(self._in_buf) >= RNNOISE_FRAME_SIZE:
            frame = np.array(
                [self._in_buf.popleft() for _ in range(RNNOISE_FRAME_SIZE)],
                dtype=np.float32,
            )
            denoised, _vad = self.backend.process_frame(frame * _PCM16_SCALE)
            scaled_back = np.clip(denoised / _PCM16_SCALE, -1.0, 1.0)
            self._out_buf.extend(float(x) for x in scaled_back)
            frames_run += 1
        out = np.array([self._out_buf.popleft() for _ in range(n)], dtype=np.float64)
        return out, frames_run


class StreamingRnnoiseProcessor:
    """Optional stereo/mono RNNoise stage with <5% CPU watchdog and honest fallback."""

    def __init__(
        self,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
        *,
        max_cpu_fraction: float = DEFAULT_MAX_CPU_FRACTION,
        backend_factory: Callable[[], RnnoiseBackend | None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self._max_cpu_fraction = float(max_cpu_fraction)
        self._factory = backend_factory or create_default_rnnoise_backend
        self._clock = clock or time.perf_counter
        self._channels: list[_ChannelFifo] = []
        self._available = False
        self._backend_name: str | None = None
        self._cpu_overloaded = False
        self._cpu_ema = 0.0
        self._overload_streak = 0
        self._init_backends()

    def _init_backends(self) -> None:
        self.close()
        left = self._safe_make_backend()
        right = self._safe_make_backend() if left is not None else None
        if left is not None and right is not None:
            self._channels = [_ChannelFifo(left), _ChannelFifo(right)]
            self._available = True
            self._backend_name = getattr(left, "name", "rnnoise")
        else:
            if left is not None:
                left.close()
            if right is not None:
                right.close()
            self._channels = []
            self._available = False
            self._backend_name = None

    def _safe_make_backend(self) -> RnnoiseBackend | None:
        try:
            return self._factory()
        except Exception:
            return None

    def reconfigure_sample_rate(self, sample_rate_hz: int) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.reset()

    def reset(self) -> None:
        self._cpu_overloaded = False
        self._cpu_ema = 0.0
        self._overload_streak = 0
        for ch in self._channels:
            ch.reset()

    def close(self) -> None:
        for ch in self._channels:
            try:
                ch.backend.close()
            except Exception:
                pass
        self._channels.clear()

    def status(self, *, enabled: bool) -> RnnoiseStatus:
        flag = bool(enabled)
        cpu_pct = round(self._cpu_ema * 100.0, 2)
        if not self._available:
            return RnnoiseStatus(
                available=False,
                enabled=flag,
                active=False,
                cpu_pct=0.0,
                cpu_overloaded=False,
                backend_name=None,
                reason=(
                    "Библиотека RNNoise не найдена — используется безопасный режим "
                    "без шумоподавления"
                ),
            )
        if self.sample_rate_hz != RNNOISE_SAMPLE_RATE_HZ:
            return RnnoiseStatus(
                available=True,
                enabled=flag,
                active=False,
                cpu_pct=cpu_pct,
                cpu_overloaded=False,
                backend_name=self._backend_name,
                reason=(
                    f"RNNoise работает только при {RNNOISE_SAMPLE_RATE_HZ} Гц "
                    f"(сейчас {self.sample_rate_hz} Гц)"
                ),
            )
        if self._cpu_overloaded:
            return RnnoiseStatus(
                available=True,
                enabled=flag,
                active=False,
                cpu_pct=cpu_pct,
                cpu_overloaded=True,
                backend_name=self._backend_name,
                reason="RNNoise отключён: превышен порог 5% CPU",
            )
        if not flag:
            return RnnoiseStatus(
                available=True,
                enabled=False,
                active=False,
                cpu_pct=cpu_pct,
                cpu_overloaded=False,
                backend_name=self._backend_name,
                reason="Шумоподавление выключено",
            )
        return RnnoiseStatus(
            available=True,
            enabled=True,
            active=True,
            cpu_pct=cpu_pct,
            cpu_overloaded=False,
            backend_name=self._backend_name,
            reason=f"RNNoise активен ({cpu_pct:.1f}% CPU)",
        )

    def process(self, work: np.ndarray, *, enabled: bool, is_mono: bool) -> np.ndarray:
        """Denoise audio in-place/copy if active & under CPU budget, else pass through."""
        if (
            not enabled
            or not self._available
            or self._cpu_overloaded
            or self.sample_rate_hz != RNNOISE_SAMPLE_RATE_HZ
            or work.shape[0] == 0
        ):
            return work

        t0 = self._clock()
        try:
            if is_mono:
                out_l, frames_run = self._channels[0].process_chunk(work[:, 0])
                result = out_l[:, None]
            else:
                out_l, frames_l = self._channels[0].process_chunk(work[:, 0])
                out_r, frames_r = self._channels[1].process_chunk(work[:, 1])
                frames_run = max(frames_l, frames_r)
                result = np.column_stack((out_l, out_r))
        except Exception:
            self._available = False
            return work

        if frames_run > 0:
            elapsed = max(0.0, self._clock() - t0)
            audio_sec = (frames_run * RNNOISE_FRAME_SIZE) / float(RNNOISE_SAMPLE_RATE_HZ)
            ratio = elapsed / audio_sec
            self._cpu_ema = ratio if self._cpu_ema == 0.0 else (0.8 * self._cpu_ema + 0.2 * ratio)
            if ratio > self._max_cpu_fraction:
                self._overload_streak += 1
                if self._overload_streak >= CPU_OVERLOAD_CONSECUTIVE_LIMIT:
                    self._cpu_overloaded = True
            else:
                self._overload_streak = max(0, self._overload_streak - 1)
        return result
