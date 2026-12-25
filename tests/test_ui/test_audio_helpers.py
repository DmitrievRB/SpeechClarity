"""Unit tests for honest RMS-matched preview rendering and preview stimulus listing."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from speechclarity.config import DATASET_DIR, SAMPLE_RATE_HZ
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import (
    BandResult,
    HearingProfile,
    ProfileExportSettings,
    ProfileMetrics,
    SoundEnhancerSettings,
)
from speechclarity.dsp import compute_rms
from speechclarity.ui.audio_helpers import (
    build_dynamic_preview_audio,
    list_clarity_stimuli,
    list_preview_stimuli,
    render_before_after_audio,
    render_enhancer_preview,
)


def _profile_with_gains(gains: dict[int, float]) -> HearingProfile:
    bands = [
        BandResult(
            band_hz=freq,
            ear=ear,  # type: ignore[arg-type]
            voice_gender="combined",
            threshold_db=20.0,
            recommended_gain_db=gain,
        )
        for ear in ("left", "right")
        for freq, gain in gains.items()
    ]
    return HearingProfile(
        timestamp=datetime(2026, 12, 24, 15, 0, tzinfo=UTC),
        headphones_model="Walker WBT-83",
        settings=ProfileExportSettings(telephone_filter_300_3400hz=False, ear_mode="separate"),
        metrics=ProfileMetrics(confidence_score=1.0),
        bands=bands,
    )


def test_render_before_after_audio_matches_rms_without_clipping() -> None:
    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    preview = repo.manifest.by_type("preview")[0]
    mono = repo.load_audio(preview.id)

    profile = _profile_with_gains({500: -2.0, 2000: 4.0, 4000: 9.0, 6000: 12.0})
    before = render_before_after_audio(
        mono, profile, corrected=False, sample_rate_hz=SAMPLE_RATE_HZ
    )
    after = render_before_after_audio(mono, profile, corrected=True, sample_rate_hz=SAMPLE_RATE_HZ)

    assert before.shape == after.shape
    assert not np.allclose(before, after)
    assert float(np.max(np.abs(after))) <= 1.0

    before_rms = compute_rms(before)
    after_rms = compute_rms(after)
    assert after_rms == pytest.approx(before_rms, rel=0.05)


def test_render_enhancer_preview_supports_rms_match_and_raw_volume_step() -> None:
    t = np.arange(SAMPLE_RATE_HZ // 4, dtype=np.float64) / SAMPLE_RATE_HZ
    mono = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    settings = SoundEnhancerSettings(
        enabled=False,  # Preview still auditions when corrected=True
        eq_left_db={4000: 8.0},
        eq_right_db={4000: 8.0},
        clarity=6.0,
        volume_db=6.0,
    )
    before = render_enhancer_preview(mono, settings, corrected=False, sample_rate_hz=SAMPLE_RATE_HZ)
    matched = render_enhancer_preview(
        mono, settings, corrected=True, match_rms=True, sample_rate_hz=SAMPLE_RATE_HZ
    )
    unmatched = render_enhancer_preview(
        mono, settings, corrected=True, match_rms=False, sample_rate_hz=SAMPLE_RATE_HZ
    )
    assert compute_rms(matched) == pytest.approx(compute_rms(before), rel=0.05)
    assert compute_rms(unmatched) > compute_rms(before) * 1.7
    assert float(np.max(np.abs(matched))) <= 1.0
    assert float(np.max(np.abs(unmatched))) <= 1.0


def test_list_preview_stimuli_balances_male_and_female_and_supplements() -> None:
    assert list_preview_stimuli(None) == []

    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    items = list_preview_stimuli(repo)
    assert len(items) >= 10
    assert len({s.id for s in items}) == len(items)
    assert sum(1 for s in items if s.voice_gender == "female") >= 5
    assert sum(1 for s in items if s.voice_gender == "male") >= 5
    preview_ids = {s.id for s in repo.manifest.by_type("preview")}
    assert preview_ids.issubset({s.id for s in items})
    for stim in items:
        assert repo.load_audio(stim.id).size > 0


def test_render_enhancer_preview_midband_preserves_hf_clarity_boost() -> None:
    from scipy import signal as sp_signal

    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    preview = repo.manifest.by_type("preview")[0]
    mono = repo.load_audio(preview.id)
    settings = SoundEnhancerSettings(enabled=True, clarity=8.0)

    before = render_enhancer_preview(mono, settings, corrected=False, sample_rate_hz=SAMPLE_RATE_HZ)
    after = render_enhancer_preview(
        mono, settings, corrected=True, match_mode="midband", sample_rate_hz=SAMPLE_RATE_HZ
    )
    mid_bp = sp_signal.butter(4, [300.0, 2000.0], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
    hf_hp = sp_signal.butter(4, 2500.0, btype="highpass", fs=SAMPLE_RATE_HZ, output="sos")

    before_mid = compute_rms(sp_signal.sosfilt(mid_bp, np.mean(before, axis=1)))
    after_mid = compute_rms(sp_signal.sosfilt(mid_bp, np.mean(after, axis=1)))
    before_hf = compute_rms(sp_signal.sosfilt(hf_hp, np.mean(before, axis=1)))
    after_hf = compute_rms(sp_signal.sosfilt(hf_hp, np.mean(after, axis=1)))

    assert after_mid == pytest.approx(before_mid, rel=0.05)
    assert after_hf > before_hf * 1.4
    assert float(np.max(np.abs(after))) <= 1.0


def test_render_enhancer_preview_peak_loud_lifts_quiet_part_of_dynamic_preview() -> None:
    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    preview = repo.manifest.by_type("preview")[0]
    mono = repo.load_audio(preview.id)
    dyn = build_dynamic_preview_audio(mono, sample_rate_hz=SAMPLE_RATE_HZ)
    assert dyn.size > mono.size * 2

    settings = SoundEnhancerSettings(enabled=True, dynamic_boost=8.0)
    before = render_enhancer_preview(dyn, settings, corrected=False, sample_rate_hz=SAMPLE_RATE_HZ)
    after = render_enhancer_preview(
        dyn, settings, corrected=True, match_mode="peak_loud", sample_rate_hz=SAMPLE_RATE_HZ
    )
    quiet_start = dyn.size - mono.size
    before_quiet_rms = compute_rms(before[quiet_start:])
    after_quiet_rms = compute_rms(after[quiet_start:])
    assert after_quiet_rms > before_quiet_rms * 1.5
    assert float(np.max(np.abs(after))) <= 1.0


def test_render_enhancer_preview_keeps_stereo_lr_eq_independent() -> None:
    t = np.arange(SAMPLE_RATE_HZ // 4, dtype=np.float64) / SAMPLE_RATE_HZ
    mono = 0.2 * np.sin(2.0 * np.pi * 4000.0 * t)
    settings = SoundEnhancerSettings(
        enabled=True, eq_left_db={4000: 8.0}, eq_right_db={4000: -8.0}
    )
    after = render_enhancer_preview(
        mono, settings, corrected=True, match_mode="none", sample_rate_hz=SAMPLE_RATE_HZ
    )
    assert after.ndim == 2 and after.shape[1] == 2
    skip = SAMPLE_RATE_HZ // 20
    assert compute_rms(after[skip:, 0]) > compute_rms(after[skip:, 1]) * 4.0


def test_list_clarity_stimuli_includes_sibilants_without_duplicates() -> None:
    assert list_clarity_stimuli(None) == []
    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    items = list_clarity_stimuli(repo)
    assert len(items) > len(repo.manifest.by_type("preview"))
    assert len({s.id for s in items}) == len(items)
    assert any(
        s.test_type in ("minimal_pair", "logatome") and (s.freq_band_hz or 0) >= 3000
        for s in items
    )
