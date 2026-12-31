"""Russian UI copy and hints for SpeechClarity."""

from __future__ import annotations

from speechclarity.config import DEFAULT_HEADPHONES_MODEL

APP_TITLE = "SpeechClarity — Персональная настройка звука"

TONE_TEST_HINT = (
    "Для каждой частоты прозвучат 3 коротких сигнала. "
    "Если ничего не слышно — нажмите «Не слышу (сделать громче)». "
    "Как только уверенно услышите звук (даже тихий) — нажмите «Слышу!»."
)

SOUND_CONTROL_HINT = "Управление звуком в реальном времени и прослушивание «До / После»."

HEADPHONE_PRESETS: tuple[str, ...] = (
    DEFAULT_HEADPHONES_MODEL,
    "Sony WH-1000XM5",
    "Sennheiser HD 600",
    "AirPods Pro",
    "Проводные наушники",
)

VBCABLE_FALLBACK_TEXT = (
    "VB-Cable не подключён — доступен безопасный режим "
    "с автосохранением и сравнением «До / После»."
)
