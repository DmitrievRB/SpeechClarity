"""Dataset manifest loading, WAV caching, and stimulus pair selection."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from speechclarity.config import DATASET_DIR, SAMPLE_RATE_HZ
from speechclarity.domain.models import Manifest, Stimulus, VoiceGender
from speechclarity.dsp.mixer import load_wav_mono

_DIGIT_RE = re.compile(r"digit_(\d)$")


class StimulusRepository:
    """Loads dataset/manifest.json and caches mono 48 kHz WAV arrays."""

    def __init__(
        self,
        manifest: Manifest,
        dataset_dir: Path = DATASET_DIR,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
    ) -> None:
        self.manifest = manifest
        self.dataset_dir = Path(dataset_dir)
        self.sample_rate_hz = sample_rate_hz
        self._cache: dict[str, np.ndarray] = {}
        self._digits_by_voice: dict[VoiceGender, dict[str, Stimulus]] = {
            "female": {},
            "male": {},
        }
        self._ax_groups: dict[tuple[int, VoiceGender], list[list[Stimulus]]] = {}
        self._index_stimuli()

    @classmethod
    def from_dataset_dir(cls, dataset_dir: Path = DATASET_DIR) -> StimulusRepository:
        manifest_path = Path(dataset_dir) / "manifest.json"
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = Manifest.model_validate(raw)
        return cls(manifest=manifest, dataset_dir=dataset_dir)

    def _index_stimuli(self) -> None:
        grouped_ax: dict[tuple[int, VoiceGender, str], list[Stimulus]] = {}
        for stim in self.manifest.stimuli:
            if stim.test_type == "digit":
                match = _DIGIT_RE.search(stim.id)
                if match:
                    self._digits_by_voice[stim.voice_gender][match.group(1)] = stim
            elif stim.test_type in ("minimal_pair", "logatome") and stim.freq_band_hz is not None:
                group_name = stim.pair_group or stim.id
                key = (stim.freq_band_hz, stim.voice_gender, group_name)
                grouped_ax.setdefault(key, []).append(stim)

        for (band_hz, voice, _group), items in grouped_ax.items():
            if len(items) >= 2:
                self._ax_groups.setdefault((band_hz, voice), []).append(items)

    def load_audio(self, stimulus_id: str) -> np.ndarray:
        """Return cached mono float64 samples for a stimulus ID."""
        if stimulus_id not in self._cache:
            stim = self.manifest.by_id(stimulus_id)
            wav_path = self.dataset_dir / stim.file
            self._cache[stimulus_id] = load_wav_mono(
                wav_path,
                expected_sample_rate_hz=self.sample_rate_hz,
            )
        return self._cache[stimulus_id]

    def get_digit_stimuli(self, voice_gender: VoiceGender) -> dict[str, Stimulus]:
        digits = self._digits_by_voice[voice_gender]
        if len(digits) < 3:
            raise ValueError(f"Insufficient digit stimuli for voice '{voice_gender}'")
        return digits

    def available_bands(self) -> list[int]:
        return sorted({band_hz for band_hz, _voice in self._ax_groups})

    def pick_ax_pair(
        self,
        band_hz: int,
        voice_gender: VoiceGender,
        *,
        is_same_pair: bool,
        rng: np.random.Generator,
    ) -> tuple[Stimulus, Stimulus]:
        """Select a same-pair (catch) or different-pair stimulus tuple for a band."""
        groups = self._ax_groups.get((band_hz, voice_gender))
        if not groups:
            raise ValueError(f"No AX stimulus pairs for band={band_hz} Hz, voice={voice_gender}")
        group = groups[int(rng.integers(0, len(groups)))]
        first_idx = int(rng.integers(0, len(group)))
        stim_a = group[first_idx]
        if is_same_pair:
            return stim_a, stim_a

        other_indices = [idx for idx in range(len(group)) if idx != first_idx]
        second_idx = other_indices[int(rng.integers(0, len(other_indices)))]
        return stim_a, group[second_idx]

    def pick_volume_choice_set(
        self,
        voice_gender: VoiceGender,
        *,
        min_choices: int = 3,
        rng: np.random.Generator,
    ) -> tuple[Stimulus, list[Stimulus]]:
        """Select a same-rhythm word/syllable group for volume threshold calibration."""
        voice_groups = [
            group
            for (_band_hz, voice), groups in self._ax_groups.items()
            if voice == voice_gender
            for group in groups
        ]
        eligible = [group for group in voice_groups if len(group) >= min_choices]
        if not eligible:
            eligible = [group for group in voice_groups if len(group) >= 2]
        if not eligible:
            raise ValueError(f"No word choice groups available for voice '{voice_gender}'")

        group = eligible[int(rng.integers(0, len(eligible)))]
        order = rng.permutation(len(group))
        shuffled_choices = [group[int(idx)] for idx in order]
        target = shuffled_choices[int(rng.integers(0, len(shuffled_choices)))]
        return target, shuffled_choices
