"""Quick-start presets, listening scenarios, and correction strength scaling."""

from __future__ import annotations

from dataclasses import dataclass

from speechclarity.config import DEFAULT_BANDS_HZ
from speechclarity.domain.models import ScenarioMode, SoundEnhancerSettings


@dataclass(frozen=True, slots=True)
class QuickPreset:
    """One-click starter profile usable without taking the hearing test."""

    id: str
    title: str
    description: str
    eq_db: dict[int, float]
    clarity: float
    dynamic_boost: float
    volume_db: float = 0.0


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Contextual adjustment applied on top of a measured or starter profile."""

    id: ScenarioMode
    title: str
    description: str
    eq_delta_db: dict[int, float]
    clarity_delta: float
    dynamic_delta: float


QUICK_PRESETS: tuple[QuickPreset, ...] = (
    QuickPreset(
        id="clear_speech",
        title="Разборчивая речь",
        description="Делает голос и согласные отчётливее без резкости.",
        eq_db={500: -1.0, 1000: 0.0, 2000: 2.0, 3000: 3.5, 4000: 4.5, 6000: 4.0, 8000: 3.0},
        clarity=4.5,
        dynamic_boost=3.0,
    ),
    QuickPreset(
        id="soft_comfort",
        title="Мягкий комфорт",
        description="Бережная настройка для долгого прослушивания и тихих голосов.",
        eq_db={500: 0.0, 1000: 0.5, 2000: 1.5, 3000: 2.0, 4000: 2.5, 6000: 1.5, 8000: 1.0},
        clarity=2.5,
        dynamic_boost=4.0,
    ),
    QuickPreset(
        id="bright_highs",
        title="Яркие высокие",
        description="Усиливает высокие частоты, если речь кажется глухой.",
        eq_db={500: -1.5, 1000: 0.0, 2000: 2.5, 3000: 5.0, 4000: 6.5, 6000: 7.0, 8000: 6.5},
        clarity=6.5,
        dynamic_boost=3.5,
    ),
)
QUICK_PRESETS_BY_ID: dict[str, QuickPreset] = {p.id: p for p in QUICK_PRESETS}

SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        id="normal",
        title="Обычный",
        description="Универсальный баланс для повседневного звука.",
        eq_delta_db={500: 0.0, 1000: 0.0, 2000: 0.0, 3000: 0.0, 4000: 0.0, 6000: 0.0, 8000: 0.0},
        clarity_delta=0.0,
        dynamic_delta=0.0,
    ),
    ScenarioSpec(
        id="calls",
        title="Звонки",
        description="Выделяет голос собеседника и убирает низкий гул.",
        eq_delta_db={500: -1.5, 1000: 0.5, 2000: 1.5, 3000: 2.0, 4000: 1.5, 6000: 0.5, 8000: 0.0},
        clarity_delta=1.5,
        dynamic_delta=1.0,
    ),
    ScenarioSpec(
        id="movies",
        title="Фильмы и ТВ",
        description="Подтягивает тихие диалоги и сглаживает перепады громкости.",
        eq_delta_db={500: -0.5, 1000: 0.5, 2000: 1.0, 3000: 1.5, 4000: 1.0, 6000: 0.5, 8000: 0.5},
        clarity_delta=1.0,
        dynamic_delta=2.5,
    ),
    ScenarioSpec(
        id="music",
        title="Музыка",
        description="Сохраняет естественную динамику и лёгкую яркость.",
        eq_delta_db={500: 0.0, 1000: 0.0, 2000: 0.0, 3000: 0.5, 4000: 0.5, 6000: 1.0, 8000: 1.5},
        clarity_delta=-1.0,
        dynamic_delta=-2.0,
    ),
)
SCENARIOS_BY_ID: dict[ScenarioMode, ScenarioSpec] = {s.id: s for s in SCENARIOS}


def _snap_half(value: float, lo: float, hi: float) -> float:
    clamped = max(lo, min(hi, float(value)))
    return round(round(clamped * 2.0) / 2.0, 1)


def resolve_base_profile(
    settings: SoundEnhancerSettings,
    *,
    preset_id: str | None = None,
) -> tuple[dict[int, float], dict[int, float], float, float]:
    """Return (base_left_db, base_right_db, base_clarity, base_dynamic) for scaling."""
    active_preset = preset_id if preset_id is not None else settings.preset_id
    if active_preset and active_preset in QUICK_PRESETS_BY_ID:
        p = QUICK_PRESETS_BY_ID[active_preset]
        return dict(p.eq_db), dict(p.eq_db), p.clarity, p.dynamic_boost
    if settings.measured_eq_db is not None:
        m_left = settings.measured_eq_db.get("left", {})
        m_right = settings.measured_eq_db.get("right", {})
        left = {b: float(m_left.get(b, 0.0)) for b in DEFAULT_BANDS_HZ}
        right = {b: float(m_right.get(b, 0.0)) for b in DEFAULT_BANDS_HZ}
        clarity = (
            float(settings.measured_clarity)
            if settings.measured_clarity is not None
            else float(settings.clarity)
        )
        dyn = (
            float(settings.measured_dynamic_boost)
            if settings.measured_dynamic_boost is not None
            else float(settings.dynamic_boost)
        )
        return left, right, clarity, dyn
    fallback = QUICK_PRESETS_BY_ID["clear_speech"]
    return dict(fallback.eq_db), dict(fallback.eq_db), fallback.clarity, fallback.dynamic_boost


def apply_profile_controls(
    settings: SoundEnhancerSettings,
    *,
    strength_pct: int | None = None,
    scenario: ScenarioMode | None = None,
    preset_id: str | None = None,
    enable_on_preset: bool = True,
) -> SoundEnhancerSettings:
    """Scale base/measured profile by correction strength (0..150%) and scenario."""
    target_strength = (
        int(max(0, min(150, strength_pct)))
        if strength_pct is not None
        else int(settings.correction_strength_pct)
    )
    target_scenario: ScenarioMode = scenario if scenario is not None else settings.scenario
    target_preset = preset_id if preset_id is not None else settings.preset_id

    base_left, base_right, base_clarity, base_dyn = resolve_base_profile(
        settings, preset_id=target_preset
    )
    scen = SCENARIOS_BY_ID.get(target_scenario, SCENARIOS_BY_ID["normal"])
    scale = target_strength / 100.0

    new_left = {
        b: _snap_half((base_left[b] + scen.eq_delta_db[b]) * scale, -12.0, 12.0)
        for b in DEFAULT_BANDS_HZ
    }
    new_right = {
        b: _snap_half((base_right[b] + scen.eq_delta_db[b]) * scale, -12.0, 12.0)
        for b in DEFAULT_BANDS_HZ
    }
    new_clarity = _snap_half((base_clarity + scen.clarity_delta) * scale, 0.0, 10.0)
    new_dyn = _snap_half((base_dyn + scen.dynamic_delta) * scale, 0.0, 10.0)

    next_enabled = settings.enabled
    if preset_id is not None and enable_on_preset:
        next_enabled = True

    return settings.model_copy(
        update={
            "enabled": next_enabled,
            "eq_left_db": new_left,
            "eq_right_db": new_right,
            "clarity": new_clarity,
            "dynamic_boost": new_dyn,
            "correction_strength_pct": target_strength,
            "scenario": target_scenario,
            "preset_id": target_preset,
        }
    )


def has_active_profile(settings: SoundEnhancerSettings, loaded_from_disk: bool) -> bool:
    """Return True if user already completed onboarding or has an existing active profile."""
    if settings.onboarding_completed:
        return True
    if not loaded_from_disk:
        return False
    return bool(
        settings.enabled
        or settings.measured_eq_db is not None
        or settings.preset_id is not None
        or settings.output_device_name is not None
        or any(abs(v) > 0.05 for v in settings.eq_left_db.values())
        or any(abs(v) > 0.05 for v in settings.eq_right_db.values())
    )
