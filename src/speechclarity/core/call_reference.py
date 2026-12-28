"""Reference level calculation and enhancer fingerprinting for call auto-leveling."""

from __future__ import annotations

import hashlib
import json

from speechclarity.config import DEFAULT_BANDS_HZ, SAMPLE_RATE_HZ
from speechclarity.core.auto_tuning import _prepare_stereo, _select_alternating_pool
from speechclarity.core.speech_level_meter import SpeechLevelMeter
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import SoundEnhancerSettings
from speechclarity.dsp.enhancer import EnhancerProcessor

DEFAULT_FALLBACK_REF_PRE_DB = -22.0
_REFERENCE_POOL_SIZE = 8
_REFERENCE_BLOCKSIZE = 512


def compute_enhancer_fingerprint(settings: SoundEnhancerSettings) -> str:
    """Return SHA-256 hex digest of timbre/WDRC settings affecting pre-volume speech level."""
    payload = {
        "eq_left_db": {
            str(b): round(float(settings.eq_left_db.get(b, 0.0)), 4) for b in DEFAULT_BANDS_HZ
        },
        "eq_right_db": {
            str(b): round(float(settings.eq_right_db.get(b, 0.0)), 4) for b in DEFAULT_BANDS_HZ
        },
        "clarity": round(float(settings.clarity), 4),
        "dynamic_boost": round(float(settings.dynamic_boost), 4),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_reference_level_db(
    repository: StimulusRepository | None,
    settings: SoundEnhancerSettings,
) -> float:
    """Compute post-WDRC (pre-volume) reference active speech level in dBFS.

    Uses the exact same ``_prepare_stereo`` (-6 dBFS headroom) preparation as
    ``VolumeComfortSession`` so call auto-leveling matches the wizard's comfort target.
    Returns ``DEFAULT_FALLBACK_REF_PRE_DB`` when ``repository`` is None or empty.
    """
    if repository is None:
        return DEFAULT_FALLBACK_REF_PRE_DB

    pool = _select_alternating_pool(repository, include_sibilants=False)[:_REFERENCE_POOL_SIZE]
    if not pool:
        return DEFAULT_FALLBACK_REF_PRE_DB

    sr = repository.sample_rate_hz or SAMPLE_RATE_HZ
    ref_settings = settings.model_copy(update={"enabled": True, "volume_db": 0.0})
    processor = EnhancerProcessor(settings=ref_settings, sample_rate_hz=sr)
    processor.set_metering_enabled(True)
    ring = processor.feature_ring
    meter = SpeechLevelMeter()
    cursor = ring.write_index

    for stim in pool:
        mono = repository.load_audio(stim.id)
        stereo = _prepare_stereo(mono, sr)
        processor.reset()
        for start in range(0, stereo.shape[0], _REFERENCE_BLOCKSIZE):
            chunk = stereo[start : start + _REFERENCE_BLOCKSIZE]
            processor.process(chunk)
            batch, cursor, _ = ring.read_since(cursor)
            if len(batch) > 0:
                meter.push(batch)

    snap = meter.snapshot()
    if snap.active_level_db is None:
        return DEFAULT_FALLBACK_REF_PRE_DB
    return float(snap.active_level_db)
