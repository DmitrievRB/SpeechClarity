"""Headless CLI smoke test running DIN + AX sessions with a VirtualListener."""

from __future__ import annotations

import argparse
from pathlib import Path

from speechclarity.config import DATASET_DIR
from speechclarity.core.simulator import BUILTIN_LISTENER_PROFILES, run_simulated_session
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.domain.models import HearingProfile, SessionSettings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SpeechClarity headless CLI smoke session")
    parser.add_argument(
        "--profile",
        choices=sorted(BUILTIN_LISTENER_PROFILES.keys()),
        default="dip_4khz_left",
        help="Built-in virtual listener profile",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help="Path to dataset directory containing manifest.json",
    )
    parser.add_argument("--telephone", action="store_true", help="Enable 300-3400 Hz bandpass")
    parser.add_argument(
        "--separate-voices",
        action="store_true",
        help="Use 12 staircases per ear (male/female separate)",
    )
    parser.add_argument(
        "--ear-mode",
        choices=["separate", "binaural"],
        default="separate",
        help="Ear presentation mode",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write resulting HearingProfile JSON",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = StimulusRepository.from_dataset_dir(args.dataset_dir)
    listener_profile = BUILTIN_LISTENER_PROFILES[args.profile]
    settings = SessionSettings(
        telephone_filter_300_3400hz=args.telephone,
        ear_mode=args.ear_mode,
        separate_voice_staircases=args.separate_voices,
    )

    result = run_simulated_session(repo, listener_profile, settings, seed=args.seed)
    validated = HearingProfile.model_validate(result.profile.model_dump())

    catch_total = sum(1 for t in result.ax_trials if t.is_same_pair)
    catch_ratio = catch_total / len(result.ax_trials) if result.ax_trials else 0.0

    print(f"Profile: {listener_profile.name} ({listener_profile.description})")
    print(f"DIN trials: {len(result.din_trials)} | DIN SRT: {validated.metrics.din_srt_db_snr} dB")
    print(
        f"AX trials: {len(result.ax_trials)} "
        f"(catch={catch_total}/{len(result.ax_trials)} = {catch_ratio:.1%})"
    )
    print(
        f"False alarm rate: {validated.metrics.false_alarm_rate} | "
        f"Confidence: {validated.metrics.confidence_score} | "
        f"Converged: {result.converged_fraction:.0%}"
    )
    print("Bands:")
    for band in validated.bands:
        print(
            f"  {band.ear:>5} | {band.band_hz:>4} Hz | {band.voice_gender:>8} | "
            f"threshold={band.threshold_db:5.2f} dB | rec_gain={band.recommended_gain_db:4.1f} dB"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved HearingProfile JSON to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
