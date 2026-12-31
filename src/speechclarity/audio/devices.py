"""Audio device discovery, host API prioritization, and safe output selection."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import sounddevice as sd

from speechclarity.config import SAMPLE_RATE_HZ

_VBCABLE_INPUT_PRIORITY = ("cable output", "vb-audio")
_VBCABLE_OUTPUT_EXCLUDE = (
    "cable input",
    "cable in",
    "vb-audio",
    "sound mapper",
    "переназначение звуковых",
    "primary sound driver",
    "первичный звуковой",
    "fxsound",
)
_WRAPPER_RE = re.compile(
    r"^\s*(?:динамики|наушники|speakers|headphones|headset)\s*\((.+)\)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class StreamDeviceInfo:
    """Descriptor for a PortAudio input or output device."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: float
    hostapi: int = 0
    hostapi_name: str = ""


def clean_device_label(raw_name: str) -> str:
    """Strip common Windows wrapper prefixes like 'Динамики (...)' for friendly matching."""
    cleaned = raw_name.strip()
    match = _WRAPPER_RE.match(cleaned)
    if match and match.group(1).strip():
        return match.group(1).strip()
    return cleaned


def hostapi_rank(hostapi_name: str) -> int:
    """Return preference rank: WASAPI (0) > DirectSound (1) > MME (2) > unknown (3) > WDM-KS (4)."""
    low = hostapi_name.lower()
    if "wasapi" in low:
        return 0
    if "directsound" in low:
        return 1
    if "mme" in low:
        return 2
    if "wdm-ks" in low:
        return 4
    return 3


def query_hostapis(sd_mod: object | None = None) -> dict[int, str]:
    """Return {hostapi_index: hostapi_name} safely even under partial test mocks."""
    mod = sd if sd_mod is None else sd_mod
    fn = getattr(mod, "query_hostapis", None)
    if not callable(fn):
        return {}
    try:
        raw = fn()
    except Exception:
        return {}
    result: dict[int, str] = {}
    for idx, api in enumerate(raw):
        if isinstance(api, dict):
            result[idx] = str(api.get("name", ""))
        else:
            result[idx] = str(getattr(api, "name", ""))
    return result


def query_all_devices(sd_mod: object | None = None) -> list[StreamDeviceInfo]:
    """Enumerate PortAudio devices enriched with host API names."""
    mod = sd if sd_mod is None else sd_mod
    hostapis = query_hostapis(mod)
    raw_devices = mod.query_devices()  # type: ignore[attr-defined]
    devices: list[StreamDeviceInfo] = []
    for idx, dev in enumerate(raw_devices):
        ha_idx = int(dev.get("hostapi", 0))
        devices.append(
            StreamDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                max_input_channels=int(dev.get("max_input_channels", 0)),
                max_output_channels=int(dev.get("max_output_channels", 0)),
                default_sample_rate=float(dev.get("default_samplerate", SAMPLE_RATE_HZ)),
                hostapi=ha_idx,
                hostapi_name=hostapis.get(ha_idx, ""),
            )
        )
    return devices


def is_excluded_output_name(name: str) -> bool:
    """Return True for VB-Cable inputs, Windows mappers, and third-party virtual drivers."""
    low = name.lower()
    return any(token in low for token in _VBCABLE_OUTPUT_EXCLUDE)


def _vbcable_candidates(devices: Sequence[StreamDeviceInfo]) -> list[StreamDeviceInfo]:
    inputs = [d for d in devices if d.max_input_channels > 0]
    matched: list[tuple[tuple[int, int, int, int], StreamDeviceInfo]] = []
    for idx, dev in enumerate(inputs):
        low = dev.name.lower()
        token_rank = next(
            (i for i, tok in enumerate(_VBCABLE_INPUT_PRIORITY) if tok in low),
            None,
        )
        if token_rank is None:
            continue
        stereo_rank = 0 if dev.max_input_channels >= 2 else 1
        ha_rank = hostapi_rank(dev.hostapi_name)
        matched.append(((token_rank, stereo_rank, ha_rank, idx), dev))
    matched.sort(key=lambda item: item[0])
    return [dev for _, dev in matched]


def find_vbcable_input_device(
    devices: Sequence[StreamDeviceInfo] | None = None,
) -> StreamDeviceInfo | None:
    """Find best VB-Cable capture device prioritizing CABLE Output, stereo, and WASAPI."""
    catalog = list(devices) if devices is not None else query_all_devices()
    candidates = _vbcable_candidates(catalog)
    return candidates[0] if candidates else None


def pick_safe_output_device(
    devices: Sequence[StreamDeviceInfo],
    *,
    hostapi: int | None = None,
) -> StreamDeviceInfo | None:
    """Pick a physical stereo output device, avoiding cables, mappers, and FxSound."""
    stereo_outputs = [d for d in devices if d.max_output_channels >= 2]
    same_api = [d for d in stereo_outputs if d.hostapi == hostapi] if hostapi is not None else []
    for pool in (same_api, stereo_outputs):
        ordered = sorted(pool, key=lambda d: hostapi_rank(d.hostapi_name))
        for dev in ordered:
            if not is_excluded_output_name(dev.name):
                return dev
    if same_api:
        return same_api[0]
    return stereo_outputs[0] if stereo_outputs else None


def match_output_device(
    devices: Sequence[StreamDeviceInfo],
    target_name: str,
    *,
    hostapi: int | None = None,
    preferred_hostapi_name: str | None = None,
) -> StreamDeviceInfo | None:
    """Find a stereo output device matching target_name on optional hostapi."""
    needle = target_name.strip().lower()
    needle_clean = clean_device_label(target_name).lower()
    if not needle:
        return None
    pool = [
        d for d in devices if d.max_output_channels >= 2 and not is_excluded_output_name(d.name)
    ]
    if hostapi is not None:
        pool = [d for d in pool if d.hostapi == hostapi]
    if not pool:
        return None

    def _score(dev: StreamDeviceInfo) -> tuple[int, int, int]:
        low = dev.name.strip().lower()
        clean = clean_device_label(dev.name).lower()
        if low == needle:
            name_rank = 0
        elif clean == needle_clean:
            name_rank = 1
        elif needle in low or needle_clean in clean:
            name_rank = 2
        else:
            return (99, 99, 99)
        pref_match = bool(
            preferred_hostapi_name
            and dev.hostapi_name.lower() == preferred_hostapi_name.lower()
        )
        pref_rank = 0 if pref_match else 1
        return (name_rank, pref_rank, hostapi_rank(dev.hostapi_name))

    scored = [(_score(d), d) for d in pool]
    scored = [item for item in scored if item[0][0] < 99]
    if not scored:
        return None
    scored.sort(key=lambda item: item[0])
    return scored[0][1]


def list_physical_output_devices(
    devices: Sequence[StreamDeviceInfo] | None = None,
) -> list[StreamDeviceInfo]:
    """Return deduplicated physical stereo output devices sorted by WASAPI priority."""
    catalog = list(devices) if devices is not None else query_all_devices()
    candidates = [
        d
        for d in catalog
        if d.max_output_channels >= 2
        and not is_excluded_output_name(d.name)
        and hostapi_rank(d.hostapi_name) < 4
    ]
    if not candidates:
        candidates = [
            d
            for d in catalog
            if d.max_output_channels >= 2 and not is_excluded_output_name(d.name)
        ]
    candidates.sort(key=lambda d: (hostapi_rank(d.hostapi_name), d.index))
    seen: set[str] = set()
    unique: list[StreamDeviceInfo] = []
    for dev in candidates:
        key = dev.name.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(dev)
    return unique


def resolve_stream_candidates(
    devices: Sequence[StreamDeviceInfo],
    *,
    input_device: int | str | None = None,
    output_device: int | str | None = None,
    output_device_name: str | None = None,
    output_hostapi: str | None = None,
) -> tuple[
    list[tuple[StreamDeviceInfo | int | str, StreamDeviceInfo | int | str | None, int, str]],
    str | None,
]:
    """Build prioritized (in_dev, out_dev, in_channels, hostapi_name) candidates.

    Returns (candidates, missing_reason_if_empty).
    """
    if input_device is not None or output_device is not None:
        in_dev: StreamDeviceInfo | int | str | None = input_device
        in_channels = 2
        in_hostapi: int | None = None
        ha_name = ""
        if input_device is None:
            vb = find_vbcable_input_device(devices)
            if vb is None:
                return [], "vbcable_missing"
            in_dev = vb
            in_channels = 2 if vb.max_input_channels >= 2 else 1
            in_hostapi = vb.hostapi
            ha_name = vb.hostapi_name
        elif isinstance(input_device, int) and 0 <= input_device < len(devices):
            in_dev = devices[input_device]
            in_hostapi = in_dev.hostapi
            ha_name = in_dev.hostapi_name

        out_dev: StreamDeviceInfo | int | str | None = output_device
        if output_device is None:
            picked = pick_safe_output_device(devices, hostapi=in_hostapi)
            out_dev = picked
        elif isinstance(output_device, int) and 0 <= output_device < len(devices):
            out_dev = devices[output_device]
        assert in_dev is not None
        return [(in_dev, out_dev, in_channels, ha_name)], None

    vb_list = _vbcable_candidates(devices)
    if not vb_list:
        return [], "vbcable_missing"

    if output_device_name:
        any_match = match_output_device(
            devices, output_device_name, preferred_hostapi_name=output_hostapi
        )
        if any_match is None:
            return [], "output_missing"

    candidates: list[
        tuple[StreamDeviceInfo | int | str, StreamDeviceInfo | int | str | None, int, str]
    ] = []
    for vb in vb_list:
        if hostapi_rank(vb.hostapi_name) >= 4:
            continue
        in_ch = 2 if vb.max_input_channels >= 2 else 1
        if output_device_name:
            out = match_output_device(
                devices,
                output_device_name,
                hostapi=vb.hostapi,
                preferred_hostapi_name=output_hostapi,
            )
            if out is not None:
                candidates.append((vb, out, in_ch, vb.hostapi_name))
        else:
            out = pick_safe_output_device(devices, hostapi=vb.hostapi)
            candidates.append((vb, out, in_ch, vb.hostapi_name))

    if not candidates and not output_device_name:
        vb = vb_list[0]
        in_ch = 2 if vb.max_input_channels >= 2 else 1
        candidates.append(
            (vb, pick_safe_output_device(devices, hostapi=vb.hostapi), in_ch, vb.hostapi_name)
        )

    if output_hostapi and len(candidates) > 1:
        pref = output_hostapi.lower()
        candidates.sort(key=lambda c: (0 if c[3].lower() == pref else 1, hostapi_rank(c[3])))

    if not candidates and output_device_name:
        # Cross-hostapi fallback if VB-Cable and chosen device lack a shared hostapi.
        vb = vb_list[0]
        out = match_output_device(
            devices, output_device_name, preferred_hostapi_name=output_hostapi
        )
        if out is not None:
            candidates.append((vb, out, 2 if vb.max_input_channels >= 2 else 1, vb.hostapi_name))

    return candidates, (None if candidates else "output_missing")


def select_candidate_sample_rates(
    in_dev: object,
    out_dev: object,
    requested_sr: int | None,
) -> list[int]:
    """Return ordered candidate sample rates (e.g., 48000 / 44100 Hz) without duplicates."""
    raw: list[int] = []
    if requested_sr is not None and requested_sr > 0:
        raw.append(int(requested_sr))
    for dev in (out_dev, in_dev):
        sr = getattr(dev, "default_sample_rate", None)
        if sr is not None:
            sr_int = int(round(float(sr)))
            if sr_int in (44100, 48000, 96000):
                raw.append(sr_int)
    raw.extend((48000, 44100))
    seen: set[int] = set()
    ordered: list[int] = []
    for rate in raw:
        if rate > 0 and rate not in seen:
            seen.add(rate)
            ordered.append(rate)
    return ordered
