"""Lock-free SPSC ring buffer for per-block DSP metering features (no Qt/Win32)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MAX_READ_RETRIES = 4


@dataclass(frozen=True, slots=True)
class BlockFeatures:
    """Batch of per-block pre/post-WDRC metering scalars."""

    pre_energy: np.ndarray
    speech_band_energy: np.ndarray
    post_energy: np.ndarray
    post_peak: np.ndarray
    dt_sec: np.ndarray

    def __len__(self) -> int:
        return int(self.dt_sec.size)

    @classmethod
    def empty(cls) -> BlockFeatures:
        empty = np.empty(0, dtype=np.float32)
        return cls(
            pre_energy=empty,
            speech_band_energy=empty.copy(),
            post_energy=empty.copy(),
            post_peak=empty.copy(),
            dt_sec=empty.copy(),
        )


class BlockFeatureRing:
    """Preallocated single-producer single-consumer ring buffer for audio block stats.

    The producer (audio callback) writes five float32 scalars and increments a monotonic
    write cursor without locks or heap allocations. The consumer copies a contiguous or
    wrapped slice and re-checks ``write_index - read_from <= capacity`` after copying to
    discard any torn read caused by writer wraparound.
    """

    def __init__(self, capacity: int = 1024) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self._pre_energy = np.zeros(self.capacity, dtype=np.float32)
        self._speech_band_energy = np.zeros(self.capacity, dtype=np.float32)
        self._post_energy = np.zeros(self.capacity, dtype=np.float32)
        self._post_peak = np.zeros(self.capacity, dtype=np.float32)
        self._dt_sec = np.zeros(self.capacity, dtype=np.float32)
        self._write_index = 0

    @property
    def write_index(self) -> int:
        """Current monotonic count of pushed blocks."""
        return self._write_index

    def push(
        self,
        pre_energy: float,
        speech_band_energy: float,
        post_energy: float,
        post_peak: float,
        dt_sec: float,
    ) -> None:
        """Write one block's metering scalars without locks or array allocations."""
        idx = self._write_index
        slot = idx % self.capacity
        self._pre_energy[slot] = pre_energy
        self._speech_band_energy[slot] = speech_band_energy
        self._post_energy[slot] = post_energy
        self._post_peak[slot] = post_peak
        self._dt_sec[slot] = dt_sec
        self._write_index = idx + 1

    def _copy_slice(self, start_slot: int, count: int) -> BlockFeatures:
        cap = self.capacity
        end_slot = start_slot + count
        if end_slot <= cap:
            return BlockFeatures(
                pre_energy=self._pre_energy[start_slot:end_slot].copy(),
                speech_band_energy=self._speech_band_energy[start_slot:end_slot].copy(),
                post_energy=self._post_energy[start_slot:end_slot].copy(),
                post_peak=self._post_peak[start_slot:end_slot].copy(),
                dt_sec=self._dt_sec[start_slot:end_slot].copy(),
            )
        second = end_slot - cap
        return BlockFeatures(
            pre_energy=np.concatenate((self._pre_energy[start_slot:], self._pre_energy[:second])),
            speech_band_energy=np.concatenate(
                (self._speech_band_energy[start_slot:], self._speech_band_energy[:second])
            ),
            post_energy=np.concatenate(
                (self._post_energy[start_slot:], self._post_energy[:second])
            ),
            post_peak=np.concatenate((self._post_peak[start_slot:], self._post_peak[:second])),
            dt_sec=np.concatenate((self._dt_sec[start_slot:], self._dt_sec[:second])),
        )

    def read_since(self, idx: int) -> tuple[BlockFeatures, int, bool]:
        """Read all unread blocks since ``idx`` as ``(features, new_idx, overrun)``."""
        cap = self.capacity
        cursor = max(0, int(idx))
        ever_overrun = False

        for _ in range(_MAX_READ_RETRIES):
            w_start = self._write_index
            if cursor > w_start:
                return BlockFeatures.empty(), w_start, True
            if w_start == cursor:
                return BlockFeatures.empty(), w_start, ever_overrun

            overrun = (w_start - cursor) > cap
            if overrun:
                ever_overrun = True
            read_from = (w_start - cap) if overrun else cursor
            count = w_start - read_from
            batch = self._copy_slice(read_from % cap, count)

            # Post-copy check rejects snapshots lapped by the writer during copying.
            w_after = self._write_index
            if (w_after - read_from) <= cap:
                return batch, w_start, ever_overrun

            ever_overrun = True
            cursor = max(0, w_after - cap)

        return BlockFeatures.empty(), self._write_index, True
