"""Structured JSONL diagnostic logger for call volume auto-leveling (no Qt/Win32)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from speechclarity.audio.level_ring import BlockFeatures
from speechclarity.core.call_auto_level import CallSummary, TrimUpdate

CALL_LOGS_SUBDIR = "call_logs"
DEFAULT_SAMPLE_INTERVAL_SEC = 0.25
DEFAULT_LOCKED_SAMPLE_INTERVAL_SEC = 4.0
DEFAULT_RETENTION_DAYS = 30
_TRIM_CHANGE_EPS_DB = 0.1
_ENERGY_FLOOR = 1e-12
_AMP_FLOOR = 1e-6


def _energy_to_db(energy: float) -> float:
    return round(10.0 * math.log10(max(float(energy), _ENERGY_FLOOR)), 2)


def _amp_to_db(amp: float) -> float:
    return round(20.0 * math.log10(max(float(amp), _AMP_FLOOR)), 2)


def _round_opt(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def _summarize_batch(batch: BlockFeatures) -> dict[str, float | int]:
    if len(batch) == 0:
        return {
            "block_count": 0,
            "batch_dt_sec": 0.0,
            "pre_rms_db": -120.0,
            "post_rms_db": -120.0,
            "speech_band_ratio": 0.0,
            "post_peak_db": -120.0,
        }
    dt = batch.dt_sec.astype(np.float64)
    total_dt = float(np.sum(dt))
    if total_dt > 0.0:
        pre_e = float(np.sum(batch.pre_energy.astype(np.float64) * dt) / total_dt)
        band_e = float(np.sum(batch.speech_band_energy.astype(np.float64) * dt) / total_dt)
        post_e = float(np.sum(batch.post_energy.astype(np.float64) * dt) / total_dt)
    else:
        pre_e = float(np.mean(batch.pre_energy))
        band_e = float(np.mean(batch.speech_band_energy))
        post_e = float(np.mean(batch.post_energy))
    ratio = band_e / max(pre_e, _ENERGY_FLOOR) if pre_e > _ENERGY_FLOOR else 0.0
    post_peak = float(np.max(batch.post_peak))
    return {
        "block_count": len(batch),
        "batch_dt_sec": round(total_dt, 3),
        "pre_rms_db": _energy_to_db(pre_e),
        "post_rms_db": _energy_to_db(post_e),
        "speech_band_ratio": round(max(0.0, min(1.0, ratio)), 3),
        "post_peak_db": _amp_to_db(post_peak),
    }


class CallDiagnosticLogger:
    """Append-only JSONL logger capturing call auto-leveling decisions and user actions."""

    def __init__(
        self,
        logs_dir: Path,
        *,
        enabled: bool = True,
        sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
        locked_sample_interval_sec: float = DEFAULT_LOCKED_SAMPLE_INTERVAL_SEC,
        retention_days: int = DEFAULT_RETENTION_DAYS,
    ) -> None:
        self.logs_dir = Path(logs_dir)
        self.enabled = bool(enabled)
        self.sample_interval_sec = max(0.0, float(sample_interval_sec))
        self.locked_sample_interval_sec = max(
            self.sample_interval_sec, float(locked_sample_interval_sec)
        )
        self.retention_days = max(1, int(retention_days))
        self._call_id: str | None = None
        self._last_phase: str | None = None
        self._last_trim_db: float | None = None
        self._last_sample_wall_sec: float | None = None
        self._last_auto_adjust_wall_sec: float | None = None
        self._seq = 0

    @property
    def active_call_id(self) -> str | None:
        return self._call_id

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def current_log_path(self, now: datetime | None = None) -> Path:
        dt = now if now is not None else datetime.now(UTC)
        return self.logs_dir / f"call_log_{dt.strftime('%Y-%m-%d')}.jsonl"

    def _prune_old_logs(self, now: datetime) -> None:
        if not self.logs_dir.exists():
            return
        cutoff = (now - timedelta(days=self.retention_days)).date()
        for path in self.logs_dir.glob("call_log_*.jsonl"):
            stem = path.stem
            date_part = stem.removeprefix("call_log_")
            try:
                file_date = datetime.strptime(date_part, "%Y-%m-%d").date()
                if file_date < cutoff:
                    path.unlink(missing_ok=True)
            except (OSError, ValueError):
                continue

    def _write_event(
        self, event: str, payload: dict[str, object], *, now: datetime | None = None
    ) -> None:
        if not self.enabled:
            return
        dt = now if now is not None else datetime.now(UTC)
        record: dict[str, object] = {
            "ts": dt.isoformat(timespec="milliseconds"),
            "call_id": self._call_id,
            "event": event,
            **payload,
        }
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            target = self.current_log_path(dt)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            return

    def start_call(
        self,
        *,
        source: str,
        ref_pre_db: float,
        base_volume_db: float,
        bias_db: float,
        learned_calls: int,
        enhancer_fingerprint: str | None,
        processing_enabled: bool,
        hotkey_label: str,
    ) -> str:
        now = datetime.now(UTC)
        self._seq += 1
        call_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{self._seq}"
        self._call_id = call_id
        self._last_phase = "listening"
        self._last_trim_db = 0.0
        self._last_sample_wall_sec = None
        self._last_auto_adjust_wall_sec = None
        if self.enabled:
            self._prune_old_logs(now)
        self._write_event(
            "call_start",
            {
                "source": source,
                "ref_pre_db": round(float(ref_pre_db), 2),
                "base_volume_db": round(float(base_volume_db), 2),
                "bias_db": round(float(bias_db), 2),
                "learned_calls": int(learned_calls),
                "enhancer_fingerprint": enhancer_fingerprint,
                "processing_enabled": bool(processing_enabled),
                "hotkey_label": hotkey_label,
            },
            now=now,
        )
        return call_id

    def log_poll(
        self, batch: BlockFeatures, update: TrimUpdate, *, overrun: bool = False
    ) -> None:
        if not self.enabled:
            self._last_phase = update.phase
            self._last_trim_db = update.target_trim_db
            return

        batch_summary = _summarize_batch(batch)
        if update.phase != self._last_phase:
            self._write_event(
                "phase_change",
                {
                    "prev_phase": self._last_phase,
                    "phase": update.phase,
                    "active_sec": round(update.active_sec, 3),
                    "wall_sec": round(update.wall_sec, 3),
                    "active_level_db": _round_opt(update.active_level_db),
                    "post_noise_db": round(update.post_noise_db, 2),
                    "peak_p99_db": _round_opt(update.peak_p99_db),
                    "confidence": round(update.confidence, 3),
                    "ideal_trim_db": _round_opt(update.ideal_trim_db),
                    "target_trim_db": round(update.target_trim_db, 2),
                    "limit_reason": update.limit_reason,
                    "user_override": update.user_override,
                    **batch_summary,
                },
            )
            if update.phase in ("provisional", "locked") and not update.user_override:
                self._last_auto_adjust_wall_sec = update.wall_sec

        if (
            self._last_trim_db is not None
            and abs(update.target_trim_db - self._last_trim_db) >= _TRIM_CHANGE_EPS_DB
        ):
            self._write_event(
                "trim_change",
                {
                    "trim_before": round(self._last_trim_db, 2),
                    "trim_after": round(update.target_trim_db, 2),
                    "ideal_trim_db": _round_opt(update.ideal_trim_db),
                    "phase": update.phase,
                    "limit_reason": update.limit_reason,
                    "active_sec": round(update.active_sec, 3),
                    "wall_sec": round(update.wall_sec, 3),
                },
            )

        sample_interval = (
            self.locked_sample_interval_sec
            if update.phase == "locked"
            else self.sample_interval_sec
        )
        if (
            self._last_sample_wall_sec is None
            or (update.wall_sec - self._last_sample_wall_sec) >= sample_interval
        ):
            self._write_event(
                "sample",
                {
                    **batch_summary,
                    "overrun": bool(overrun),
                    "phase": update.phase,
                    "is_speech_now": update.is_speech_now,
                    "active_sec": round(update.active_sec, 3),
                    "wall_sec": round(update.wall_sec, 3),
                    "active_level_db": _round_opt(update.active_level_db),
                    "post_noise_db": round(update.post_noise_db, 2),
                    "peak_p99_db": _round_opt(update.peak_p99_db),
                    "confidence": round(update.confidence, 3),
                    "ideal_trim_db": _round_opt(update.ideal_trim_db),
                    "target_trim_db": round(update.target_trim_db, 2),
                    "limit_reason": update.limit_reason,
                },
            )
            self._last_sample_wall_sec = update.wall_sec

        self._last_phase = update.phase
        self._last_trim_db = update.target_trim_db

    def log_user_adjust(
        self, *, step_db: float, trim_before: float, update: TrimUpdate
    ) -> None:
        sec_since_auto = (
            None
            if self._last_auto_adjust_wall_sec is None
            else round(max(0.0, update.wall_sec - self._last_auto_adjust_wall_sec), 3)
        )
        self._write_event(
            "user_adjust",
            {
                "step_db": round(float(step_db), 2),
                "trim_before": round(float(trim_before), 2),
                "trim_after": round(update.target_trim_db, 2),
                "wall_sec": round(update.wall_sec, 3),
                "sec_since_auto_adjust": sec_since_auto,
                "active_sec": round(update.active_sec, 3),
                "active_level_db": _round_opt(update.active_level_db),
                "post_noise_db": round(update.post_noise_db, 2),
                "peak_p99_db": _round_opt(update.peak_p99_db),
                "limit_reason": update.limit_reason,
            },
        )
        self._last_phase = update.phase
        self._last_trim_db = update.target_trim_db

    def log_remeasure(
        self, *, prev_phase: str, prev_trim_db: float, update: TrimUpdate
    ) -> None:
        self._write_event(
            "remeasure",
            {
                "prev_phase": prev_phase,
                "prev_trim_db": round(float(prev_trim_db), 2),
                "phase": update.phase,
                "target_trim_db": round(update.target_trim_db, 2),
            },
        )
        self._last_phase = update.phase
        self._last_trim_db = update.target_trim_db
        self._last_sample_wall_sec = None
        self._last_auto_adjust_wall_sec = None

    def log_processing_state(
        self, *, processing_enabled: bool, update: TrimUpdate | None
    ) -> None:
        self._write_event(
            "processing_state",
            {
                "processing_enabled": bool(processing_enabled),
                "phase": None if update is None else update.phase,
                "target_trim_db": None if update is None else round(update.target_trim_db, 2),
                "active_sec": None if update is None else round(update.active_sec, 3),
                "wall_sec": None if update is None else round(update.wall_sec, 3),
            },
        )

    def end_call(self, *, reason: str, summary: CallSummary, bias_before: float) -> None:
        bias_after = round(summary.bias_db, 2)
        bias_before_r = round(float(bias_before), 2)
        self._write_event(
            "call_end",
            {
                "reason": reason,
                "active_sec": round(summary.active_sec, 3),
                "wall_sec": round(summary.wall_sec, 3),
                "active_level_db": _round_opt(summary.active_level_db),
                "auto_trim_db": _round_opt(summary.auto_trim_db),
                "final_trim_db": round(summary.final_trim_db, 2),
                "had_user_adjust": summary.had_user_adjust,
                "learned": summary.learned,
                "bias_before": bias_before_r,
                "bias_after": bias_after,
                "bias_delta": round(bias_after - bias_before_r, 2),
                "learned_calls": summary.learned_calls,
            },
        )
        self._call_id = None
        self._last_phase = None
        self._last_trim_db = None
        self._last_sample_wall_sec = None
        self._last_auto_adjust_wall_sec = None
