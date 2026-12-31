"""Unit tests for CallAutoLevelSession state machine, limits, learning, and JSON I/O."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from speechclarity.audio.level_ring import BlockFeatures
from speechclarity.core.call_auto_level import CallAutoLevelSession
from speechclarity.domain.call_level import (
    CallAutoLevelProfile,
    CallRecord,
    load_call_level_profile,
)


def _speech_batch(
    duration_sec: float,
    *,
    active_db: float = -22.0,
    noise_db: float = -60.0,
    peak_db: float | None = None,
    dt_sec: float = 0.02,
    speech_ratio: float = 0.65,
) -> BlockFeatures:
    """Build synthetic modulated speech frames with controlled active/noise/peak dB."""
    n = max(1, int(round(duration_sec / dt_sec)))
    pre_e = np.empty(n, dtype=np.float32)
    post_e = np.empty(n, dtype=np.float32)
    peaks = np.empty(n, dtype=np.float32)
    active_e = 10.0 ** (active_db / 10.0)
    noise_e = 10.0 ** (noise_db / 10.0)
    peak_amp = (
        math.sqrt(active_e * 2.0) if peak_db is None else (10.0 ** (peak_db / 20.0))
    )

    for i in range(n):
        # 5 frames loud, 3 frames quiet pause -> passes 30% activity and std >= 3.5 dB.
        is_loud = (i % 8) < 5
        e = active_e if is_loud else noise_e
        pre_e[i] = e
        post_e[i] = e
        peaks[i] = peak_amp if is_loud else math.sqrt(noise_e * 2.0)

    band_e = pre_e * speech_ratio
    dt = np.full(n, dt_sec, dtype=np.float32)
    return BlockFeatures(
        pre_energy=pre_e,
        speech_band_energy=band_e,
        post_energy=post_e,
        post_peak=peaks,
        dt_sec=dt,
    )


def _run_stepwise(session: CallAutoLevelSession, batch: BlockFeatures, step: int = 1):
    last = None
    for i in range(0, len(batch), step):
        sub = BlockFeatures(
            pre_energy=batch.pre_energy[i : i + step],
            speech_band_energy=batch.speech_band_energy[i : i + step],
            post_energy=batch.post_energy[i : i + step],
            post_peak=batch.post_peak[i : i + step],
            dt_sec=batch.dt_sec[i : i + step],
        )
        last = session.push_frames(sub)
    return last


def test_quiet_and_loud_caller_converge_with_provisional_70_to_100_percent() -> None:
    # Quiet caller (~6 dB quieter than ref=-22 dB).
    profile = CallAutoLevelProfile()
    session = CallAutoLevelSession(profile, ref_pre_db=-22.0)
    u0 = session.start_call(base_volume_db=0.0)
    assert u0.phase == "listening"
    assert u0.target_trim_db == 0.0

    # First 2.4 s -> provisional (~1.6 s active -> 70% of full target).
    batch_1 = _speech_batch(2.4, active_db=-28.0)
    u_prov = _run_stepwise(session, batch_1)
    assert u_prov is not None
    assert u_prov.phase == "provisional"
    assert u_prov.ideal_trim_db is not None
    assert 4.0 <= u_prov.ideal_trim_db <= 8.0
    assert u_prov.target_trim_db == pytest.approx(u_prov.ideal_trim_db * 0.7, abs=0.35)

    # Next 6.0 s -> locked at 100% (within ±1.5 dB of ref - measured active level).
    u_lock = _run_stepwise(session, _speech_batch(6.0, active_db=-28.0))
    assert u_lock is not None
    assert u_lock.phase == "locked"
    assert u_lock.target_trim_db == pytest.approx(u_lock.ideal_trim_db, abs=0.1)
    assert u_lock.active_level_db is not None
    expected_trim = -22.0 - u_lock.active_level_db
    assert abs(u_lock.target_trim_db - expected_trim) <= 1.5

    # Loud "Hello!" followed by softer normal speech stabilizes at 100%.
    session_hello = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    session_hello.start_call(base_volume_db=0.0)
    u_p = _run_stepwise(session_hello, _speech_batch(2.4, active_db=-14.0))
    assert u_p is not None and u_p.phase == "provisional"
    assert u_p.ideal_trim_db is not None and u_p.target_trim_db > u_p.ideal_trim_db
    # Only 70% of the harsh cut is applied early.
    assert u_p.target_trim_db == pytest.approx(u_p.ideal_trim_db * 0.7, abs=0.5)
    u_final = _run_stepwise(session_hello, _speech_batch(6.0, active_db=-22.0))
    assert u_final is not None and u_final.phase == "locked"
    assert u_final.target_trim_db > u_p.target_trim_db


def test_timeout_low_confidence_does_not_apply_correction() -> None:
    profile = CallAutoLevelProfile(max_wait_for_speech_sec=12.0)
    session = CallAutoLevelSession(profile, ref_pre_db=-22.0)
    session.start_call(base_volume_db=0.0)
    # After 10.2 s of silence, still waiting patiently for speech.
    upd_wait = _run_stepwise(session, _speech_batch(10.2, active_db=-80.0, noise_db=-80.0))
    assert upd_wait is not None
    assert upd_wait.phase == "listening"
    assert upd_wait.target_trim_db == 0.0

    # Only after max_wait_for_speech_sec does it lock with unrecognized message.
    upd = _run_stepwise(session, _speech_batch(2.3, active_db=-80.0, noise_db=-80.0))
    assert upd is not None
    assert upd.phase == "locked"
    assert upd.target_trim_db == 0.0
    assert upd.message_key == "unrecognized"


def test_long_ringing_then_quiet_speech_still_auto_levels() -> None:
    session = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    session.start_call(base_volume_db=0.0)
    # 15 s of silence/ringing before the caller answers.
    upd_wait = _run_stepwise(session, _speech_batch(15.0, active_db=-80.0, noise_db=-80.0))
    assert upd_wait is not None
    assert upd_wait.phase == "listening"

    # Quiet caller starts speaking after 15 s -> provisional -> locked with boost.
    upd_prov = _run_stepwise(session, _speech_batch(2.5, active_db=-30.0, noise_db=-68.0))
    assert upd_prov is not None
    assert upd_prov.phase == "provisional"
    assert upd_prov.target_trim_db > 0.0

    upd_lock = _run_stepwise(session, _speech_batch(6.0, active_db=-30.0, noise_db=-68.0))
    assert upd_lock is not None
    assert upd_lock.phase == "locked"
    assert upd_lock.target_trim_db > 4.0


def test_user_adjust_locks_immediately_and_remeasure_keeps_current_level() -> None:
    session = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    session.start_call(base_volume_db=0.0)
    _run_stepwise(session, _speech_batch(2.4, active_db=-28.0))
    before_manual = session.current_trim_db

    upd = session.user_adjust(1.5)
    assert upd.phase == "locked"
    assert upd.user_override is True
    assert upd.target_trim_db == pytest.approx(before_manual + 1.5, abs=0.01)

    # Subsequent loud frames must NOT alter the manually locked trim.
    after_loud = _run_stepwise(session, _speech_batch(4.0, active_db=-10.0))
    assert after_loud is not None
    assert after_loud.phase == "locked"
    assert after_loud.target_trim_db == pytest.approx(upd.target_trim_db, abs=0.01)

    # Remeasure restarts listening from the current level (no jump to 0).
    re = session.remeasure()
    assert re.phase == "listening"
    assert re.target_trim_db == pytest.approx(upd.target_trim_db, abs=0.01)
    assert re.user_override is False


def test_limiters_peak_noise_range_and_slew_rate() -> None:
    # Peak limiter.
    s_peak = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    s_peak.start_call(base_volume_db=0.0)
    u_peak = _run_stepwise(s_peak, _speech_batch(8.0, active_db=-32.0, peak_db=-4.0))
    assert u_peak is not None and u_peak.phase == "locked"
    assert u_peak.limit_reason == "peak"
    assert u_peak.target_trim_db <= 2.5  # -1.8 - (-4.0) = +2.2 -> 2.0

    # Noise limiter (active_db=-32, noise_db=-53 -> noise_cap = +3.0 dB).
    s_noise = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    s_noise.start_call(base_volume_db=0.0)
    u_noise = _run_stepwise(s_noise, _speech_batch(8.0, active_db=-32.0, noise_db=-53.0))
    assert u_noise is not None and u_noise.phase == "locked"
    assert u_noise.limit_reason == "noise"
    assert u_noise.target_trim_db <= 3.5

    # Range limiter (base_volume_db=+8.0 -> trim_max=+4.0).
    s_range = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    s_range.start_call(base_volume_db=8.0)
    u_range = _run_stepwise(s_range, _speech_batch(8.0, active_db=-32.0, noise_db=-70.0))
    assert u_range is not None and u_range.phase == "locked"
    assert u_range.limit_reason == "range"
    assert u_range.target_trim_db == pytest.approx(4.0, abs=0.01)

    # Slew rate <= 12 dB/s.
    s_slew = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    s_slew.start_call(base_volume_db=0.0)
    big_quiet = _speech_batch(3.0, active_db=-34.0, noise_db=-75.0, dt_sec=0.05)
    prev = 0.0
    for i in range(len(big_quiet)):
        sub = BlockFeatures(
            pre_energy=big_quiet.pre_energy[i : i + 1],
            speech_band_energy=big_quiet.speech_band_energy[i : i + 1],
            post_energy=big_quiet.post_energy[i : i + 1],
            post_peak=big_quiet.post_peak[i : i + 1],
            dt_sec=big_quiet.dt_sec[i : i + 1],
        )
        upd = s_slew.push_frames(sub)
        assert abs(upd.target_trim_db - prev) <= 12.0 * 0.05 + 1e-3
        prev = upd.target_trim_db


def test_adaptive_bias_learning_alpha_schedule_cap_and_history_limit() -> None:
    profile = CallAutoLevelProfile()
    session = CallAutoLevelSession(profile, ref_pre_db=-22.0)

    # Calls 1..3 use alpha=0.5, calls 4+ use alpha=0.3; delta=+2.0 dB (well below +12 dB ceiling).
    expected_biases = [1.0, 2.0, 3.0, 3.6, 4.2]
    for expected in expected_biases:
        session.start_call(base_volume_db=-4.0)
        # 14 s wall -> ~8.75 s active (>= 8.0 s required for learning).
        _run_stepwise(session, _speech_batch(14.0, active_db=-20.0))
        session.user_adjust(2.0)
        summary = session.end_call()
        assert summary.learned is True
        assert profile.bias_db == pytest.approx(expected, abs=0.25)

    # Cap at +10.0 dB (use louder caller + negative base volume so output ceiling isn't hit).
    for _ in range(8):
        session.start_call(base_volume_db=-10.0)
        _run_stepwise(session, _speech_batch(14.0, active_db=-14.0))
        session.user_adjust(8.0)
        session.end_call()
    assert profile.bias_db == 10.0

    # History capped to 30 entries.
    for idx in range(35):
        profile.append_record(
            CallRecord(
                active_level_db=-22.0,
                auto_trim_db=0.0,
                final_trim_db=float(idx % 5),
                active_sec=10.0,
            )
        )
    assert len(profile.history) == 30


def test_profile_json_roundtrip_and_corrupt_file_fallback(tmp_path: Path) -> None:
    target = tmp_path / "call_auto_level.json"
    missing_prof, loaded, warning = load_call_level_profile(target)
    assert loaded is False
    assert warning is None
    assert missing_prof.bias_db == 0.0

    prof = CallAutoLevelProfile(bias_db=-2.5, learned_calls=4, overlay_pos=(100, 200))
    prof.save_json(target)
    restored, loaded, warning = load_call_level_profile(target)
    assert loaded is True
    assert warning is None
    assert restored.bias_db == -2.5
    assert restored.learned_calls == 4
    assert restored.overlay_pos == (100, 200)
    assert restored.hotkey.label == "Win + ~/ё"

    target.write_text("{broken json", encoding="utf-8")
    fallback, loaded, warning = load_call_level_profile(target)
    assert loaded is False
    assert warning is not None
    assert fallback.bias_db == 0.0


def test_quiet_caller_with_negative_base_volume_can_use_up_to_18db_trim() -> None:
    profile = CallAutoLevelProfile(bias_db=6.85)
    session = CallAutoLevelSession(profile, ref_pre_db=-23.76)
    session.start_call(base_volume_db=-6.0)
    upd = _run_stepwise(session, _speech_batch(8.0, active_db=-35.0, noise_db=-72.0))
    assert upd is not None
    assert upd.phase == "locked"
    assert 15.5 <= upd.target_trim_db <= 18.0
    assert -6.0 + upd.target_trim_db <= 12.0

    very_quiet_session = CallAutoLevelSession(CallAutoLevelProfile(bias_db=6.85), ref_pre_db=-23.76)
    very_quiet_session.start_call(base_volume_db=-6.0)
    upd_cap = _run_stepwise(
        very_quiet_session, _speech_batch(8.0, active_db=-39.0, noise_db=-78.0)
    )
    assert upd_cap is not None
    assert upd_cap.phase == "locked"
    assert upd_cap.target_trim_db == pytest.approx(18.0, abs=0.01)
    assert upd_cap.limit_reason == "range"


def test_locked_phase_adapts_down_on_louder_speech_and_respects_manual_override() -> None:
    session = CallAutoLevelSession(CallAutoLevelProfile(), ref_pre_db=-22.0)
    session.start_call(base_volume_db=0.0)
    u_lock = _run_stepwise(session, _speech_batch(8.0, active_db=-28.0, noise_db=-70.0))
    assert u_lock is not None and u_lock.phase == "locked"
    initial_trim = u_lock.target_trim_db
    assert initial_trim >= 4.0

    # Small fluctuation (±1.5 dB) stays inside deadband without moving gain.
    u_small = _run_stepwise(session, _speech_batch(5.0, active_db=-26.5, noise_db=-70.0))
    assert u_small is not None and u_small.phase == "locked"
    assert u_small.target_trim_db == pytest.approx(initial_trim, abs=0.01)

    # Caller becomes much louder (-14 dB, loud peaks) -> gain smoothly lowers.
    u_louder = _run_stepwise(
        session, _speech_batch(8.0, active_db=-14.0, peak_db=-2.0, noise_db=-70.0)
    )
    assert u_louder is not None and u_louder.phase == "locked"
    assert u_louder.target_trim_db < initial_trim - 6.0

    # Manual adjustment freezes locked adaptation completely.
    u_manual = session.user_adjust(1.0)
    assert u_manual.user_override is True
    u_after_manual = _run_stepwise(
        session, _speech_batch(8.0, active_db=-32.0, noise_db=-70.0)
    )
    assert u_after_manual is not None
    assert u_after_manual.target_trim_db == pytest.approx(u_manual.target_trim_db, abs=0.01)
