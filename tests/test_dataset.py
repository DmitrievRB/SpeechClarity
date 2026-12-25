"""Tests for offline dataset generator and generated Russian WAV dataset."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speechclarity.config import (
    DATASET_DIR,
    DEFAULT_BANDS_HZ,
    LUFS_TOLERANCE_DB,
    PROJECT_ROOT,
    SAMPLE_RATE_HZ,
    TARGET_LUFS,
)
from speechclarity.domain.models import Manifest, VoiceGender


def _load_generator():
    tools_dir = str(PROJECT_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import generate_dataset

    return generate_dataset


class FakeTTSProvider:
    """Deterministic offline TTS stub returning synthetic speech-like tone bursts."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, VoiceGender]] = []

    async def synthesize(self, text: str, voice_gender: VoiceGender) -> tuple[np.ndarray, int]:
        self.calls.append((text, voice_gender))
        dur_sec = 0.45 if len(text) < 15 else 1.2
        t = np.arange(int(self.sample_rate * dur_sec), dtype=np.float64) / self.sample_rate
        f0 = 130.0 if voice_gender == "male" else 220.0
        speech = 0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.15 * np.sin(2.0 * np.pi * (f0 * 3.0) * t)
        silence = np.zeros(int(self.sample_rate * 0.2), dtype=np.float64)
        stereo = np.column_stack([np.concatenate([silence, speech, silence])] * 2)
        return stereo, self.sample_rate


def test_trim_silence_removes_leading_and_trailing_zeros() -> None:
    gen = _load_generator()
    t = np.arange(int(SAMPLE_RATE_HZ * 0.3), dtype=np.float64) / SAMPLE_RATE_HZ
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    padded = np.concatenate([np.zeros(SAMPLE_RATE_HZ), tone, np.zeros(SAMPLE_RATE_HZ)])
    trimmed = gen.trim_silence(padded, SAMPLE_RATE_HZ)
    assert len(trimmed) < len(padded) * 0.3
    assert len(trimmed) >= len(tone)


def test_trim_silence_rejects_pure_silence() -> None:
    gen = _load_generator()
    with pytest.raises(ValueError, match="silent"):
        gen.trim_silence(np.zeros(SAMPLE_RATE_HZ), SAMPLE_RATE_HZ)


def test_normalize_lufs_handles_spiky_transient_without_clipping() -> None:
    gen = _load_generator()
    t = np.arange(int(SAMPLE_RATE_HZ * 0.5), dtype=np.float64) / SAMPLE_RATE_HZ
    sig = 0.05 * np.sin(2.0 * np.pi * 300.0 * t)
    sig[5000:5030] = 0.9
    norm = gen.normalize_lufs(sig, SAMPLE_RATE_HZ, TARGET_LUFS)
    lufs = gen.measure_lufs(norm, SAMPLE_RATE_HZ)
    assert abs(lufs - TARGET_LUFS) <= LUFS_TOLERANCE_DB
    assert float(np.max(np.abs(norm))) <= 1.0


def test_generate_dataset_with_fake_provider_and_skip_existing(tmp_path: Path) -> None:
    gen = _load_generator()
    specs = [
        gen.StimulusSpec(
            "female_digit_0", "female/digit_0.wav", "ноль", "female", "digit", None, "digits"
        ),
        gen.StimulusSpec(
            "male_4000_sa", "male/4000_sa.wav", "са", "male", "logatome", 4000, "sibilants_4k"
        ),
        gen.StimulusSpec(
            "female_preview_01", "preview/female_preview_01.wav", "Тест речи.", "female", "preview"
        ),
    ]
    provider = FakeTTSProvider()
    manifest = asyncio.run(gen.generate_dataset(tmp_path, provider, specs=specs))
    assert len(provider.calls) == 3
    assert len(manifest.stimuli) == 3
    assert (tmp_path / "manifest.json").exists()

    for stim in manifest.stimuli:
        info = sf.info(tmp_path / stim.file)
        assert info.samplerate == SAMPLE_RATE_HZ
        assert info.channels == 1
        assert info.subtype == "PCM_16"

    provider_skip = FakeTTSProvider()
    asyncio.run(gen.generate_dataset(tmp_path, provider_skip, skip_existing=True, specs=specs))
    assert len(provider_skip.calls) == 0


def test_generated_dataset_manifest_and_audio_invariants() -> None:
    gen = _load_generator()
    manifest_path = DATASET_DIR / "manifest.json"
    assert manifest_path.exists(), "dataset/manifest.json missing; run tools/generate_dataset.py"

    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert manifest.sample_rate_hz == SAMPLE_RATE_HZ
    assert manifest.target_lufs == TARGET_LUFS
    assert len(manifest.stimuli) >= 60

    ids = [s.id for s in manifest.stimuli]
    files = [s.file for s in manifest.stimuli]
    assert len(ids) == len(set(ids))
    assert len(files) == len(set(files))

    for stim in manifest.stimuli:
        wav_path = DATASET_DIR / stim.file
        assert wav_path.exists(), f"Missing WAV file: {wav_path}"
        info = sf.info(wav_path)
        assert info.samplerate == SAMPLE_RATE_HZ
        assert info.channels == 1
        assert info.subtype == "PCM_16"

        data, sr = sf.read(wav_path, dtype="float64", always_2d=False)
        assert sr == SAMPLE_RATE_HZ
        peak = float(np.max(np.abs(data)))
        assert 0.01 < peak <= 1.0
        lufs = gen.measure_lufs(data, sr)
        assert abs(lufs - TARGET_LUFS) <= LUFS_TOLERANCE_DB, f"{stim.file}: {lufs:.2f} LUFS"


def test_generated_dataset_coverage_across_bands_digits_and_previews() -> None:
    manifest = Manifest.model_validate_json(
        (DATASET_DIR / "manifest.json").read_text(encoding="utf-8")
    )

    digits = manifest.by_type("digit")
    for voice in ("female", "male"):
        assert len([s for s in digits if s.voice_gender == voice]) == 10

    previews = manifest.by_type("preview")
    for voice in ("female", "male"):
        voice_previews = [s for s in previews if s.voice_gender == voice]
        assert len(voice_previews) >= 2
        assert all(s.file.startswith("preview/") for s in voice_previews)

    for band_hz in DEFAULT_BANDS_HZ:
        for voice in ("female", "male"):
            band_items = manifest.by_band(band_hz, voice_gender=voice)
            assert len(band_items) >= 4, f"Too few stimuli for {band_hz} Hz ({voice})"
            groups: dict[str, int] = {}
            for item in band_items:
                assert item.pair_group is not None
                groups[item.pair_group] = groups.get(item.pair_group, 0) + 1
            assert all(count >= 2 for count in groups.values())
