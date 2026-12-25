"""Offline dataset generator for SpeechClarity Russian speech stimuli."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import edge_tts
import imageio_ffmpeg
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

from speechclarity.config import DATASET_DIR, LUFS_TOLERANCE_DB, SAMPLE_RATE_HZ, TARGET_LUFS
from speechclarity.domain.models import Manifest, Stimulus, StimulusType, VoiceGender

logger = logging.getLogger("generate_dataset")
CATALOG_PATH = Path(__file__).with_name("stimulus_catalog.json")
EDGE_VOICES: dict[VoiceGender, str] = {
    "female": "ru-RU-SvetlanaNeural",
    "male": "ru-RU-DmitryNeural",
}
SILERO_SPEAKERS: dict[VoiceGender, str] = {"female": "baya", "male": "aidar"}
SILERO_URL = "https://models.silero.ai/models/tts/ru/v4_ru.pt"
SILERO_CACHE = Path.home() / ".cache" / "speechclarity" / "v4_ru.pt"


class StimulusSpec(NamedTuple):
    """Blueprint for a single stimulus before synthesis."""

    id: str
    rel_file: str
    text: str
    voice_gender: VoiceGender
    test_type: StimulusType
    freq_band_hz: int | None = None
    pair_group: str | None = None


class TTSProvider(Protocol):
    """Protocol for speech synthesis backends."""

    async def synthesize(self, text: str, voice_gender: VoiceGender) -> tuple[np.ndarray, int]:
        """Synthesize text into a mono audio array and its sample rate."""


class EdgeTTSProvider:
    """Microsoft Edge neural TTS backend decoded via ffmpeg."""

    def __init__(
        self,
        voices: dict[VoiceGender, str] | None = None,
        timeout_sec: float = 10.0,
        max_retries: int = 6,
        delay_sec: float = 0.5,
    ) -> None:
        self.voices = voices or dict(EDGE_VOICES)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.delay_sec = delay_sec
        self._ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    async def synthesize(self, text: str, voice_gender: VoiceGender) -> tuple[np.ndarray, int]:
        voice = self.voices[voice_gender]
        candidates = (text, f"{text}.", f"{text.capitalize()}!")
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            tts_text = candidates[(attempt - 1) % len(candidates)]
            try:
                if self.delay_sec > 0:
                    await asyncio.sleep(self.delay_sec)
                with tempfile.TemporaryDirectory() as tmp_dir:
                    mp3_path = Path(tmp_dir) / "tts.mp3"
                    comm = edge_tts.Communicate(tts_text, voice, receive_timeout=8, max_retries=0)
                    await asyncio.wait_for(comm.save(str(mp3_path)), timeout=self.timeout_sec)
                    return _decode_mp3_to_48k_mono(self._ffmpeg_exe, mp3_path), SAMPLE_RATE_HZ
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                wait_sec = min(10.0, 1.0 * attempt)
                logger.warning(
                    "EdgeTTS %d/%d failed for %r (%s): %s",
                    attempt, self.max_retries, text, voice_gender, exc,
                )
                await asyncio.sleep(wait_sec)
        raise RuntimeError(f"EdgeTTS failed for {text!r} ({voice_gender})") from last_exc


class SileroTTSProvider:
    """Offline Silero v4 Russian neural TTS backend (native 48 kHz)."""

    def __init__(
        self,
        speakers: dict[VoiceGender, str] | None = None,
        model_path: Path = SILERO_CACHE,
    ) -> None:
        self.speakers = speakers or dict(SILERO_SPEAKERS)
        self.model_path = model_path
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            import torch

            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.model_path.exists():
                torch.hub.download_url_to_file(SILERO_URL, str(self.model_path))
            model = torch.package.PackageImporter(str(self.model_path)).load_pickle(
                "tts_models", "model"
            )
            model.to(torch.device("cpu"))
            self._model = model
        return self._model

    async def synthesize(self, text: str, voice_gender: VoiceGender) -> tuple[np.ndarray, int]:
        model = self._get_model()
        speaker = self.speakers[voice_gender]
        audio = model.apply_tts(text=text, speaker=speaker, sample_rate=SAMPLE_RATE_HZ)
        return audio.detach().cpu().numpy().astype(np.float64), SAMPLE_RATE_HZ


class AutoTTSProvider:
    """Use EdgeTTS first and fall back to offline SileroTTS if EdgeTTS fails."""

    def __init__(self) -> None:
        self._edge = EdgeTTSProvider(max_retries=2, delay_sec=0.3)
        self._silero: SileroTTSProvider | None = None

    async def synthesize(self, text: str, voice_gender: VoiceGender) -> tuple[np.ndarray, int]:
        try:
            return await self._edge.synthesize(text, voice_gender)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Falling back to SileroTTS for %r (%s): %s", text, voice_gender, exc)
            if self._silero is None:
                self._silero = SileroTTSProvider()
            return await self._silero.synthesize(text, voice_gender)


def _decode_mp3_to_48k_mono(ffmpeg_exe: str, mp3_path: Path) -> np.ndarray:
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(mp3_path),
        "-ac", "1", "-ar", str(SAMPLE_RATE_HZ), "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    audio = np.frombuffer(res.stdout, dtype=np.float32).astype(np.float64)
    if audio.size == 0:
        raise ValueError(f"Decoded empty audio from {mp3_path}")
    return audio


def to_48k_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert mono/stereo array at any sample rate to 48 kHz mono float64."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Audio must be non-empty 1D or 2D array")
    if sample_rate != SAMPLE_RATE_HZ:
        gcd = math.gcd(SAMPLE_RATE_HZ, sample_rate)
        arr = resample_poly(arr, SAMPLE_RATE_HZ // gcd, sample_rate // gcd)
    return arr


def trim_silence(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE_HZ,
    threshold_db: float = -45.0,
    padding_ms: float = 25.0,
    edge_fade_ms: float = 5.0,
) -> np.ndarray:
    """Trim leading and trailing silence while keeping safety padding and edge fades."""
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        raise ValueError("Audio signal is silent")
    threshold = max(1e-4, peak * (10.0 ** (threshold_db / 20.0)))
    active = np.flatnonzero(np.abs(audio) > threshold)
    if active.size == 0:
        return audio.copy()
    pad = int(round(sample_rate * padding_ms / 1000.0))
    start, end = max(0, int(active[0]) - pad), min(len(audio), int(active[-1]) + 1 + pad)
    trimmed = audio[start:end].copy()
    fade = min(int(round(sample_rate * edge_fade_ms / 1000.0)), len(trimmed) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        trimmed[:fade] *= ramp
        trimmed[-fade:] *= ramp[::-1]
    return trimmed


def measure_lufs(audio: np.ndarray, sample_rate: int = SAMPLE_RATE_HZ) -> float:
    """Measure integrated LUFS, tiling utterances shorter than ITU 400 ms block size."""
    min_samples = int(0.4 * sample_rate) + 1
    if len(audio) < min_samples:
        measured = np.tile(audio, (min_samples // len(audio)) + 1)
    else:
        measured = audio
    return float(pyln.Meter(sample_rate).integrated_loudness(measured))


def normalize_lufs(
    audio: np.ndarray, sample_rate: int = SAMPLE_RATE_HZ, target_lufs: float = TARGET_LUFS
) -> np.ndarray:
    """Normalize audio to target LUFS with soft-knee peak limiting below 1.0."""
    out = audio.copy()
    thresh, ceiling = 0.75, 0.98
    for _ in range(4):
        current = measure_lufs(out, sample_rate)
        if not math.isfinite(current):
            raise ValueError("Cannot normalize non-finite loudness")
        out = out * (10.0 ** ((target_lufs - current) / 20.0))
        peak = float(np.max(np.abs(out)))
        if peak <= ceiling:
            break
        over = np.maximum(0.0, np.abs(out) - thresh)
        span = ceiling - thresh
        out = np.where(
            np.abs(out) > thresh, np.sign(out) * (thresh + span * np.tanh(over / span)), out
        )
    return np.clip(out, -0.99, 0.99)


def process_audio(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float, float]:
    """Convert, trim silence, normalize to TARGET_LUFS, and return (audio, lufs, duration_sec)."""
    trimmed = trim_silence(to_48k_mono(audio, sample_rate), SAMPLE_RATE_HZ)
    norm = normalize_lufs(trimmed, SAMPLE_RATE_HZ, TARGET_LUFS)
    return norm, round(measure_lufs(norm, SAMPLE_RATE_HZ), 2), round(len(norm) / SAMPLE_RATE_HZ, 3)


def build_stimulus_specs(catalog_path: Path = CATALOG_PATH) -> list[StimulusSpec]:
    """Load Russian speech audiometry catalog and expand across male/female voices."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    specs: list[StimulusSpec] = []
    voices: tuple[VoiceGender, ...] = ("female", "male")
    for voice in voices:
        for item in catalog["digits"]:
            specs.append(StimulusSpec(
                f"{voice}_digit_{item['slug']}", f"{voice}/digit_{item['slug']}.wav",
                item["text"], voice, "digit", pair_group="digits",
            ))
        for band_str, groups in catalog["bands"].items():
            band_hz = int(band_str)
            for group in groups:
                for slug, text in group["items"]:
                    specs.append(StimulusSpec(
                        f"{voice}_{band_hz}_{slug}", f"{voice}/{band_hz}_{slug}.wav",
                        text, voice, group["test_type"], band_hz, group["pair_group"],
                    ))
        for item in catalog["previews"]:
            specs.append(StimulusSpec(
                f"{voice}_{item['slug']}", f"preview/{voice}_{item['slug']}.wav",
                item["text"], voice, "preview",
            ))
    return specs


async def generate_dataset(
    output_dir: Path,
    provider: TTSProvider,
    *,
    skip_existing: bool = False,
    specs: list[StimulusSpec] | None = None,
) -> Manifest:
    """Generate WAV dataset and write manifest.json into output_dir."""
    target_specs = specs if specs is not None else build_stimulus_specs()
    for sub in ("male", "female", "preview"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    stimuli: list[Stimulus] = []
    total = len(target_specs)
    for idx, spec in enumerate(target_specs, start=1):
        wav_path = output_dir / spec.rel_file
        if not (skip_existing and wav_path.exists()):
            raw_audio, raw_sr = await provider.synthesize(spec.text, spec.voice_gender)
            processed, _, _ = process_audio(raw_audio, raw_sr)
            sf.write(wav_path, processed, SAMPLE_RATE_HZ, subtype="PCM_16")
        saved_data, saved_sr = sf.read(wav_path, dtype="float64", always_2d=False)
        lufs = round(measure_lufs(saved_data, saved_sr), 2)
        duration_sec = round(len(saved_data) / saved_sr, 3)
        if abs(lufs - TARGET_LUFS) > LUFS_TOLERANCE_DB:
            raise ValueError(
                f"{spec.rel_file} LUFS {lufs} outside {TARGET_LUFS} ± {LUFS_TOLERANCE_DB}"
            )
        logger.info(
            "[%d/%d] Ready %s (%.2f LUFS, %.3fs)", idx, total, spec.rel_file, lufs, duration_sec
        )
        stimuli.append(Stimulus(
            id=spec.id, file=spec.rel_file, text=spec.text, voice_gender=spec.voice_gender,
            freq_band_hz=spec.freq_band_hz, pair_group=spec.pair_group,
            test_type=spec.test_type, lufs=lufs, duration_sec=duration_sec,
        ))
    manifest = Manifest(sample_rate_hz=SAMPLE_RATE_HZ, target_lufs=TARGET_LUFS, stimuli=stimuli)
    (output_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Saved manifest.json (%d stimuli) to %s", len(stimuli), output_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SpeechClarity WAV dataset.")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--provider", choices=("auto", "edge", "silero"), default="auto")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers
    )
    providers: dict[str, TTSProvider] = {
        "edge": EdgeTTSProvider(), "silero": SileroTTSProvider(), "auto": AutoTTSProvider(),
    }
    asyncio.run(
        generate_dataset(
            args.output_dir, providers[args.provider], skip_existing=args.skip_existing
        )
    )


if __name__ == "__main__":
    main()
