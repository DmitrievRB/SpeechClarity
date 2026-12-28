"""Unit tests for call reference level calculation and enhancer fingerprinting."""

from __future__ import annotations

import math

import numpy as np
import pytest

from speechclarity.config import DATASET_DIR, SAMPLE_RATE_HZ
from speechclarity.core.auto_tuning import _prepare_stereo
from speechclarity.core.call_reference import (
    DEFAULT_FALLBACK_REF_PRE_DB,
    compute_enhancer_fingerprint,
    compute_reference_level_db,
)
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.enhancer import apply_enhancer


def test_fallback_reference_when_repository_is_none() -> None:
    settings = SoundEnhancerSettings(enabled=True)
    assert compute_reference_level_db(None, settings) == DEFAULT_FALLBACK_REF_PRE_DB


def test_fingerprint_stability_and_sensitivity() -> None:
    base = SoundEnhancerSettings(
        enabled=True,
        eq_left_db={500: 1.0, 4000: 4.0},
        eq_right_db={500: -1.0, 4000: 3.0},
        clarity=5.0,
        dynamic_boost=4.0,
        volume_db=-3.0,
        headphones_model="Model A",
    )
    same_timbre = base.model_copy(
        update={
            "enabled": False,
            "volume_db": 6.0,
            "headphones_model": "Model B",
            "eq_left_db": {4000: 4.0, 500: 1.0},
        }
    )
    changed_eq = base.model_copy(update={"eq_left_db": {500: 1.0, 4000: 4.5}})
    changed_clarity = base.model_copy(update={"clarity": 6.0})
    changed_wdrc = base.model_copy(update={"dynamic_boost": 5.0})

    fp = compute_enhancer_fingerprint(base)
    assert fp == compute_enhancer_fingerprint(same_timbre)
    assert fp != compute_enhancer_fingerprint(changed_eq)
    assert fp != compute_enhancer_fingerprint(changed_clarity)
    assert fp != compute_enhancer_fingerprint(changed_wdrc)


@pytest.mark.skipif(not (DATASET_DIR / "manifest.json").exists(), reason="dataset missing")
def test_reference_level_matches_volume_comfort_prepare_stereo_headroom() -> None:
    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    settings = SoundEnhancerSettings(enabled=True, volume_db=6.0)
    ref_db = compute_reference_level_db(repo, settings)

    # Compare directly against _prepare_stereo(-6 dB) output used by VolumeComfortSession.
    previews = repo.manifest.by_type("preview")[:6]
    sr = repo.sample_rate_hz or SAMPLE_RATE_HZ
    zero_vol_cfg = settings.model_copy(update={"enabled": True, "volume_db": 0.0})
    processed = [
        apply_enhancer(_prepare_stereo(repo.load_audio(s.id), sr), zero_vol_cfg, sample_rate_hz=sr)
        for s in previews
    ]
    joined = np.vstack(processed)
    expected_db = 10.0 * math.log10(float(np.mean(np.square(joined))))
    assert abs(ref_db - expected_db) <= 1.5
    # Verify volume_db=6.0 did NOT leak into ref_pre_db.
    alt_ref = compute_reference_level_db(repo, settings.model_copy(update={"volume_db": -9.0}))
    assert abs(ref_db - alt_ref) < 1e-6
    # Verify -6 dB headroom is reflected (well below raw -16 LUFS).
    assert -28.0 <= ref_db <= -18.0
