"""Helpers for loading SoundEnhancerSettings safely and summarizing profiles in Russian."""

from __future__ import annotations

from pathlib import Path

from speechclarity.config import DEFAULT_BANDS_HZ
from speechclarity.domain.models import SoundEnhancerSettings


def load_active_enhancer_settings(
    path: Path,
) -> tuple[SoundEnhancerSettings, bool, str | None]:
    """Load SoundEnhancerSettings from JSON with safe fallback to defaults.

    Returns (settings, loaded_from_disk, warning_message).
    """
    target = Path(path)
    if not target.exists():
        return SoundEnhancerSettings(), False, None
    try:
        loaded = SoundEnhancerSettings.load_json(target)
        return loaded, True, None
    except Exception as exc:
        warning = (
            f"Не удалось прочитать {target.name} ({exc}). "
            "Загружены безопасные настройки по умолчанию."
        )
        return SoundEnhancerSettings(), False, warning


def _describe_clarity(value: float) -> str:
    if value < 0.25:
        return "выключена"
    if value <= 3.0:
        return "мягкая (лёгкий акцент на 2.5–6.5 кГц)"
    if value <= 6.5:
        return "умеренная (повышенная разборчивость согласных)"
    return "выраженная (сильный акцент на 2.5–6.5 кГц)"


def _describe_dynamic(value: float) -> str:
    if value < 0.25:
        return "выключено"
    if value <= 3.0:
        return "мягкий подъём тихих звуков"
    if value <= 6.5:
        return "среднее выравнивание тихих согласных"
    return "сильное динамическое усиление тихой речи"


def _describe_volume(volume_db: float) -> str:
    if abs(volume_db) < 0.25:
        return "без изменения громкости (0.0 дБ)"
    if volume_db > 0:
        return f"усиление {volume_db:+.1f} дБ"
    return f"ослабление {volume_db:+.1f} дБ"


def _describe_eq(settings: SoundEnhancerSettings) -> str:
    left = settings.eq_left_db
    right = settings.eq_right_db
    all_gains = [left[b] for b in DEFAULT_BANDS_HZ] + [right[b] for b in DEFAULT_BANDS_HZ]
    if max(abs(g) for g in all_gains) < 0.5:
        return "Эквалайзер: ровный (0 дБ) — частотная коррекция не задана."

    low_avg = sum(left[b] + right[b] for b in (500, 1000)) / 4.0
    high_bands = (2000, 3000, 4000, 6000, 8000)
    high_avg = sum(left[b] + right[b] for b in high_bands) / (2.0 * len(high_bands))
    max_asym = max(abs(left[b] - right[b]) for b in DEFAULT_BANDS_HZ)
    parts: list[str] = []

    if high_avg >= 1.5:
        parts.append(f"подъём высоких частот (2–8 кГц, в среднем {high_avg:+.1f} дБ)")
    elif high_avg <= -1.5:
        parts.append(f"снижение высоких частот (2–8 кГц, в среднем {high_avg:+.1f} дБ)")

    if low_avg >= 1.5:
        parts.append(f"подъём низких/средних (0.5–1 кГц, {low_avg:+.1f} дБ)")
    elif low_avg <= -1.5:
        parts.append(f"ослабление низких/средних (0.5–1 кГц, {low_avg:+.1f} дБ)")

    if not parts:
        parts.append("умеренная точечная коррекция по полосам")

    if max_asym >= 0.5:
        left_mean = sum(left[b] for b in DEFAULT_BANDS_HZ) / len(DEFAULT_BANDS_HZ)
        right_mean = sum(right[b] for b in DEFAULT_BANDS_HZ) / len(DEFAULT_BANDS_HZ)
        stronger = "левое ухо" if left_mean >= right_mean else "правое ухо"
        parts.append(
            f"индивидуальные L/R профили — асимметрия L/R до {max_asym:.1f} дБ "
            f"(сильнее усилено {stronger})"
        )
    else:
        parts.append("баланс L/R симметричный (разница < 0.5 дБ)")

    return "Эквалайзер: " + "; ".join(parts) + "."


def _describe_measured_diff(settings: SoundEnhancerSettings) -> str | None:
    has_measured = any(
        item is not None
        for item in (
            settings.measured_eq_db,
            settings.measured_clarity,
            settings.measured_dynamic_boost,
            settings.measured_volume_db,
        )
    )
    if not has_measured:
        return None

    diffs: list[str] = []
    if settings.measured_eq_db is not None:
        m_left = settings.measured_eq_db.get("left", {})
        m_right = settings.measured_eq_db.get("right", {})
        max_eq_diff = 0.0
        for band in DEFAULT_BANDS_HZ:
            dl = abs(settings.eq_left_db[band] - m_left.get(band, 0.0))
            dr = abs(settings.eq_right_db[band] - m_right.get(band, 0.0))
            max_eq_diff = max(max_eq_diff, dl, dr)
        if max_eq_diff >= 0.25:
            diffs.append(f"EQ (макс. Δ {max_eq_diff:.1f} дБ)")

    if (
        settings.measured_clarity is not None
        and abs(settings.clarity - settings.measured_clarity) >= 0.1
    ):
        diffs.append(f"Чёткость ({settings.measured_clarity:.1f} → {settings.clarity:.1f})")

    if (
        settings.measured_dynamic_boost is not None
        and abs(settings.dynamic_boost - settings.measured_dynamic_boost) >= 0.1
    ):
        diffs.append(
            f"Динам. усиление ({settings.measured_dynamic_boost:.1f} → "
            f"{settings.dynamic_boost:.1f})"
        )

    if (
        settings.measured_volume_db is not None
        and abs(settings.volume_db - settings.measured_volume_db) >= 0.1
    ):
        diffs.append(
            f"Громкость ({settings.measured_volume_db:+.1f} → "
            f"{settings.volume_db:+.1f} дБ)"
        )

    if not diffs:
        return "Сравнение с тестом: параметры точно совпадают с измеренным профилем."
    return "Ручные правки относительно теста: " + ", ".join(diffs) + "."


def _describe_volume_safety(settings: SoundEnhancerSettings) -> str:
    has_compensation = (
        any(abs(settings.eq_left_db[b]) >= 0.5 for b in DEFAULT_BANDS_HZ)
        or any(abs(settings.eq_right_db[b]) >= 0.5 for b in DEFAULT_BANDS_HZ)
        or settings.clarity >= 0.5
        or settings.dynamic_boost >= 0.5
    )
    if settings.volume_db > 6.0:
        return (
            f"Безопасность громкости: высокий уровень ({settings.volume_db:+.1f} дБ) — "
            "попробуйте снизить общую громкость за счёт точной доводки L/R EQ и Чёткости."
        )
    if settings.volume_db <= 0.0 and has_compensation:
        return (
            "Безопасность громкости: щадящий уровень — разборчивость поддерживается "
            "индивидуальной частотной коррекцией без лишнего подъёма громкости."
        )
    return (
        "Безопасность громкости: старайтесь держать минимально комфортную громкость, "
        "опираясь на индивидуальные L/R частоты."
    )


def format_enhancer_summary(settings: SoundEnhancerSettings) -> str:
    """Build a human-readable Russian summary of active enhancer settings."""
    state = "Вкл" if settings.enabled else "Выкл"
    lines = [
        f"Профиль: {state} • Наушники: {settings.headphones_model}",
        _describe_eq(settings),
        f"Чёткость: {settings.clarity:.1f} / 10 — {_describe_clarity(settings.clarity)}.",
        (
            f"Динамическое усиление: {settings.dynamic_boost:.1f} / 10 — "
            f"{_describe_dynamic(settings.dynamic_boost)}."
        ),
        f"Громкость: {_describe_volume(settings.volume_db)}.",
        _describe_volume_safety(settings),
    ]
    diff_line = _describe_measured_diff(settings)
    if diff_line:
        lines.append(diff_line)
    else:
        lines.append("Тест ещё не проводился — можно пройти 4-этапную настройку.")
    return "\n".join(lines)


def format_applied_banner(settings: SoundEnhancerSettings) -> str:
    """Build a concise notification banner after transferring wizard test results."""
    ts = settings.timestamp.strftime("%d.%m.%Y %H:%M")
    return (
        f"Применены результаты теста ({ts}, {settings.headphones_model}): "
        f"Чёткость {settings.clarity:.1f}, "
        f"Динам. усиление {settings.dynamic_boost:.1f}, "
        f"Громкость {settings.volume_db:+.1f} дБ."
    )


def describe_live_stream_status(
    live_stream,
    *,
    hold_bypass_active: bool,
    fallback_text: str,
    cyan_color: str,
    muted_color: str,
    override: str | None = None,
) -> tuple[str, str]:
    """Return human-friendly (status_text, hex_color) for the main screen banner."""
    if override:
        return override, "#fcd34d"
    if hold_bypass_active:
        return "Сравнение: звучит оригинал без обработки", "#fcd34d"
    if live_stream is None:
        return fallback_text, muted_color
    if getattr(live_stream, "device_lost", False):
        return live_stream.last_error or "Наушники отключены — ожидаем подключение...", "#fcd34d"
    if live_stream.is_running:
        in_name = getattr(live_stream, "active_input_name", None) or "VB-Cable"
        if live_stream.is_bypassed:
            return f"{in_name} · Обычный звук (улучшение выкл)", muted_color
        return f"{in_name} · Улучшение активно", cyan_color
    if live_stream.using_fallback:
        err = live_stream.last_error or fallback_text
        return f"Безопасный режим: {err}", "#fcd34d"
    return "На паузе", muted_color
