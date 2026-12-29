"""Unit tests for CallDiagnosticLogger JSONL writing, pruning, and error safety."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from speechclarity.audio.level_ring import BlockFeatures
from speechclarity.core.call_auto_level import CallSummary, TrimUpdate
from speechclarity.core.call_logger import CallDiagnosticLogger


def _make_batch(*, blocks: int = 2, pre_db: float = -20.0, post_db: float = -18.0) -> BlockFeatures:
    pre_e = 10.0 ** (pre_db / 10.0)
    post_e = 10.0 ** (post_db / 10.0)
    return BlockFeatures(
        pre_energy=np.full(blocks, pre_e, dtype=np.float32),
        speech_band_energy=np.full(blocks, pre_e * 0.65, dtype=np.float32),
        post_energy=np.full(blocks, post_e, dtype=np.float32),
        post_peak=np.full(blocks, 0.2, dtype=np.float32),
        dt_sec=np.full(blocks, 0.05, dtype=np.float32),
    )


def _make_update(
    *,
    phase: str = "listening",
    target_trim_db: float = 0.0,
    ideal_trim_db: float | None = None,
    active_sec: float = 0.0,
    wall_sec: float = 0.1,
    active_level_db: float | None = -20.0,
    limit_reason: str | None = None,
    user_override: bool = False,
) -> TrimUpdate:
    return TrimUpdate(
        phase=phase,  # type: ignore[arg-type]
        target_trim_db=target_trim_db,
        ideal_trim_db=ideal_trim_db,
        active_sec=active_sec,
        wall_sec=wall_sec,
        confidence=0.8,
        is_speech_now=True,
        active_level_db=active_level_db,
        post_noise_db=-60.0,
        peak_p99_db=-6.0,
        limit_reason=limit_reason,  # type: ignore[arg-type]
        message_key=None,
        user_override=user_override,
    )


def _read_events(logs_dir: Path) -> list[dict[str, object]]:
    files = sorted(logs_dir.glob("call_log_*.jsonl"))
    assert len(files) == 1
    lines = [line for line in files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_full_call_lifecycle_jsonl_and_sample_interval(tmp_path: Path) -> None:
    logger = CallDiagnosticLogger(tmp_path, enabled=True, sample_interval_sec=0.25)
    call_id = logger.start_call(
        source="hotkey",
        ref_pre_db=-22.0,
        base_volume_db=-1.0,
        bias_db=0.5,
        learned_calls=1,
        enhancer_fingerprint="abc123",
        processing_enabled=True,
        hotkey_label="Win + ~/ё",
    )
    assert call_id

    batch = _make_batch()
    # First poll logs sample at wall_sec=0.10
    logger.log_poll(batch, _make_update(wall_sec=0.10, target_trim_db=0.0))
    # Too soon for another sample (0.20 - 0.10 < 0.25)
    logger.log_poll(batch, _make_update(wall_sec=0.20, target_trim_db=0.0))
    # Phase change + trim change + sample (0.40 - 0.10 >= 0.25)
    logger.log_poll(
        batch,
        _make_update(
            phase="provisional",
            wall_sec=0.40,
            active_sec=1.6,
            ideal_trim_db=-4.0,
            target_trim_db=-2.8,
        ),
        overrun=True,
    )
    logger.log_user_adjust(
        step_db=1.5,
        trim_before=-2.8,
        update=_make_update(
            phase="locked",
            wall_sec=1.9,
            active_sec=2.5,
            target_trim_db=-1.3,
            user_override=True,
        ),
    )
    logger.log_remeasure(
        prev_phase="locked",
        prev_trim_db=-1.3,
        update=_make_update(phase="listening", wall_sec=0.0, target_trim_db=-1.3),
    )
    logger.log_processing_state(
        processing_enabled=False,
        update=_make_update(phase="listening", wall_sec=0.2, target_trim_db=-1.3),
    )
    summary = CallSummary(
        active_sec=9.5,
        wall_sec=12.0,
        active_level_db=-18.0,
        auto_trim_db=-4.0,
        final_trim_db=-1.3,
        had_user_adjust=True,
        learned=True,
        bias_db=1.85,
        learned_calls=2,
        record=None,
    )
    logger.end_call(reason="overlay_close", summary=summary, bias_before=0.5)

    events = _read_events(tmp_path)
    names = [e["event"] for e in events]
    assert names == [
        "call_start",
        "sample",
        "phase_change",
        "trim_change",
        "sample",
        "user_adjust",
        "remeasure",
        "processing_state",
        "call_end",
    ]
    assert all(e["call_id"] == call_id for e in events)
    assert events[0]["source"] == "hotkey"
    assert events[4]["overrun"] is True
    assert events[4]["speech_band_ratio"] == pytest.approx(0.65, abs=0.01)
    assert events[5]["sec_since_auto_adjust"] == pytest.approx(1.5)
    assert events[-1]["reason"] == "overlay_close"
    assert events[-1]["learned"] is True
    assert events[-1]["bias_before"] == pytest.approx(0.5)
    assert events[-1]["bias_after"] == pytest.approx(1.85)
    assert events[-1]["bias_delta"] == pytest.approx(1.35)
    assert logger.active_call_id is None


def test_disabled_logger_writes_nothing(tmp_path: Path) -> None:
    logger = CallDiagnosticLogger(tmp_path, enabled=False)
    logger.start_call(
        source="hotkey",
        ref_pre_db=-22.0,
        base_volume_db=0.0,
        bias_db=0.0,
        learned_calls=0,
        enhancer_fingerprint=None,
        processing_enabled=True,
        hotkey_label="Win + ~/ё",
    )
    logger.log_poll(_make_batch(), _make_update(phase="provisional", target_trim_db=-2.0))
    logger.log_user_adjust(
        step_db=1.5,
        trim_before=-2.0,
        update=_make_update(phase="locked", target_trim_db=-0.5, user_override=True),
    )
    logger.end_call(
        reason="manual",
        summary=CallSummary(
            active_sec=0.0,
            wall_sec=1.0,
            active_level_db=None,
            auto_trim_db=None,
            final_trim_db=-0.5,
            had_user_adjust=True,
            learned=False,
            bias_db=0.0,
            learned_calls=0,
            record=None,
        ),
        bias_before=0.0,
    )
    assert list(tmp_path.glob("call_log_*.jsonl")) == []


def test_prune_old_logs_keeps_recent_and_ignores_unrelated(tmp_path: Path) -> None:
    old_date = (datetime.now(UTC) - timedelta(days=45)).strftime("%Y-%m-%d")
    recent_date = (datetime.now(UTC) - timedelta(days=5)).strftime("%Y-%m-%d")
    old_file = tmp_path / f"call_log_{old_date}.jsonl"
    recent_file = tmp_path / f"call_log_{recent_date}.jsonl"
    other_file = tmp_path / "call_log_invalid.jsonl"
    for f in (old_file, recent_file, other_file):
        f.write_text("{}\n", encoding="utf-8")

    logger = CallDiagnosticLogger(tmp_path, enabled=True, retention_days=30)
    logger.start_call(
        source="tray",
        ref_pre_db=-22.0,
        base_volume_db=0.0,
        bias_db=0.0,
        learned_calls=0,
        enhancer_fingerprint=None,
        processing_enabled=True,
        hotkey_label="Win + ~/ё",
    )
    assert not old_file.exists()
    assert recent_file.exists()
    assert other_file.exists()


def test_write_event_swallows_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    logger = CallDiagnosticLogger(tmp_path, enabled=True)

    def _boom(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "open", _boom)
    logger.start_call(
        source="hotkey",
        ref_pre_db=-22.0,
        base_volume_db=0.0,
        bias_db=0.0,
        learned_calls=0,
        enhancer_fingerprint=None,
        processing_enabled=True,
        hotkey_label="Win + ~/ё",
    )


def test_locked_phase_throttles_sample_interval(tmp_path: Path) -> None:
    logger = CallDiagnosticLogger(
        tmp_path,
        enabled=True,
        sample_interval_sec=0.25,
        locked_sample_interval_sec=4.0,
    )
    logger.start_call(
        source="hotkey",
        ref_pre_db=-22.0,
        base_volume_db=0.0,
        bias_db=0.0,
        learned_calls=0,
        enhancer_fingerprint=None,
        processing_enabled=True,
        hotkey_label="Win + ~/ё",
    )
    batch = _make_batch()
    # Transition to locked at wall_sec=10.0 emits phase_change + sample.
    logger.log_poll(batch, _make_update(phase="locked", wall_sec=10.0, active_sec=4.5))
    # Intermediate locked polls (< 4.0 s elapsed) emit no extra samples.
    for w in (10.5, 11.0, 12.0, 13.5):
        logger.log_poll(batch, _make_update(phase="locked", wall_sec=w, active_sec=5.0))
    # Poll at 14.0 s (delta == 4.0 s) emits one new sample.
    logger.log_poll(batch, _make_update(phase="locked", wall_sec=14.0, active_sec=5.5))

    events = _read_events(tmp_path)
    samples = [e for e in events if e["event"] == "sample"]
    assert [s["wall_sec"] for s in samples] == [10.0, 14.0]
