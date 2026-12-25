"""DSP math package exports."""

from speechclarity.dsp.enhancer import EnhancerProcessor, apply_enhancer
from speechclarity.dsp.filters import (
    apply_eq_bands,
    apply_fade,
    bandpass_filter,
    peaking_eq,
    soft_limit,
)
from speechclarity.dsp.mixer import (
    PreampMode,
    build_ax_stimulus_pair,
    load_wav_mono,
    pan_mono_to_stereo,
    process_speech,
)
from speechclarity.dsp.noise import compute_rms, generate_pink_noise, scale_noise_to_snr

__all__ = [
    "EnhancerProcessor",
    "PreampMode",
    "apply_enhancer",
    "apply_eq_bands",
    "apply_fade",
    "bandpass_filter",
    "build_ax_stimulus_pair",
    "compute_rms",
    "generate_pink_noise",
    "load_wav_mono",
    "pan_mono_to_stereo",
    "peaking_eq",
    "process_speech",
    "scale_noise_to_snr",
    "soft_limit",
]
