"""Unit tests for BlockFeatureRing SPSC buffer."""

from __future__ import annotations

import numpy as np

from speechclarity.audio.level_ring import BlockFeatureRing


def test_order_and_periodic_50ms_reads_without_loss() -> None:
    ring = BlockFeatureRing(capacity=64)
    cursor = ring.write_index
    collected_pre: list[float] = []
    dt = 512.0 / 48000.0
    total_blocks = 120

    # Simulate 50 ms reader polling every ~5 blocks (wraps ring almost twice).
    for i in range(total_blocks):
        ring.push(float(i), float(i) * 0.5, float(i) * 2.0, float(i) * 0.01, dt)
        if (i + 1) % 5 == 0 or i == total_blocks - 1:
            batch, cursor, overrun = ring.read_since(cursor)
            assert overrun is False
            collected_pre.extend(batch.pre_energy.tolist())

    assert collected_pre == [float(i) for i in range(total_blocks)]
    empty, same_cursor, overrun = ring.read_since(cursor)
    assert len(empty) == 0
    assert same_cursor == total_blocks
    assert overrun is False


def test_overrun_returns_freshest_capacity_items_in_order() -> None:
    ring = BlockFeatureRing(capacity=8)
    for i in range(13):
        ring.push(float(i), 0.1, float(i) + 1.0, 0.5, 0.01)

    batch, new_idx, overrun = ring.read_since(0)
    assert overrun is True
    assert new_idx == 13
    np.testing.assert_allclose(batch.pre_energy, np.arange(5, 13, dtype=np.float32))
    np.testing.assert_allclose(batch.post_energy, np.arange(6, 14, dtype=np.float32))


def test_post_copy_wraparound_check_discards_torn_read_and_retries() -> None:
    ring = BlockFeatureRing(capacity=8)
    for i in range(8):
        ring.push(float(i), 0.0, float(i), 0.1, 0.01)

    original_copy = ring._copy_slice
    injected = False

    def _lap_once(start_slot: int, count: int):
        nonlocal injected
        result = original_copy(start_slot, count)
        if not injected:
            injected = True
            # Writer laps slot 0..1 while consumer was copying.
            ring.push(100.0, 0.0, 100.0, 0.2, 0.01)
            ring.push(101.0, 0.0, 101.0, 0.2, 0.01)
        return result

    ring._copy_slice = _lap_once  # type: ignore[method-assign]
    batch, new_idx, overrun = ring.read_since(0)
    assert injected is True
    assert overrun is True
    assert new_idx == 10
    expected = np.array([2, 3, 4, 5, 6, 7, 100, 101], dtype=np.float32)
    np.testing.assert_allclose(batch.pre_energy, expected)


def test_continuous_wraparound_exhausts_retries_safely() -> None:
    ring = BlockFeatureRing(capacity=4)
    for i in range(4):
        ring.push(float(i), 0.0, 0.0, 0.0, 0.01)

    original_copy = ring._copy_slice

    def _always_lap(start_slot: int, count: int):
        result = original_copy(start_slot, count)
        ring.push(99.0, 0.0, 0.0, 0.0, 0.01)
        return result

    ring._copy_slice = _always_lap  # type: ignore[method-assign]
    batch, new_idx, overrun = ring.read_since(0)
    assert len(batch) == 0
    assert overrun is True
    assert new_idx == ring.write_index
