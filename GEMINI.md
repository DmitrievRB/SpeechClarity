# SpeechClarity — инструкции проекта

Локальное десктопное приложение Windows для персональной настройки и живой обработки звука (`PySide6`, сборка в `.exe` через `PyInstaller`). План: [PLAN.md](PLAN.md), история изменений: [CHANGELOG.md](CHANGELOG.md).

## Карта модулей
- `src/speechclarity/config.py` — пути (`PROJECT_ROOT`, `DATASET_DIR`, `RESULTS_DIR` → `%LOCALAPPDATA%\SpeechClarity` в frozen-режиме), `migrate_legacy_results`, `DEFAULT_HEADPHONES_MODEL`, DSP-константы.
- `src/speechclarity/domain/` — Pydantic v2 контракты (`models.py`, `call_level.py`).
- `src/speechclarity/dsp/` — чистая математика без Qt (`filters.py`, `noise.py`, `mixer.py`, `wdrc.py`, `enhancer.py`).
- `src/speechclarity/audio/` — протокол `AudioBackend`, `sounddevice_backend.py`, `fake_backend.py`, `volume.py`, `level_ring.py`, `live_stream.py`, `call_detector.py`.
- `src/speechclarity/core/` — логика без UI (`stimuli.py`, `tone_session.py`, `speech_tuning_session.py`, `auto_tuning.py`, `sound_profiles.py`, `speech_level_meter.py`, `call_reference.py`, `call_auto_level.py`, `call_logger.py`).
- `src/speechclarity/ui/` — интерфейс `PySide6` (`main.py`, `tray.py`, `smoke.py`, `sound_control_view.py`, `sound_controls_panel.py`, `fine_tuning_section.py`, `first_run_wizard.py`, `first_run_steps.py`, `details_view.py`, `wizard_view.py`, `eq_step_widget.py`, `speech_tuning_step_widget.py`, `auto_step_widgets.py`, `wizard_done_widget.py`, `test_view.py`, `eq_faders_widget.py`, `hero_banner_widget.py`, `preview_bar_widget.py`, `signal_lamp_widget.py`, `hotkey.py`, `call_overlay.py`, `call_mode_controller.py`, `call_settings_card.py`, `call_apps_widget.py`, `autostart.py`, `theme.py`, `texts.py`).
- `tools/` — офлайн-утилиты (`generate_dataset.py`, `stimulus_catalog.json`, `build_exe.ps1`).
- `tests/` — зеркало модулей (`test_config.py`, `test_domain_models.py`, `test_dataset.py`, `test_audio/`, `test_dsp/`, `test_core/`, `test_ui/`).

## Окружение и команды
- Python venv: `.venv\Scripts\python.exe`
- Тесты: `.venv\Scripts\pytest.exe -v`
- Линтер: `.venv\Scripts\ruff.exe check src tests tools`
- Smoke-проверка GUI: `$env:QT_QPA_PLATFORM='offscreen'; .venv\Scripts\python.exe -m speechclarity.ui.main --smoke`
- Перед `tools/build_exe.ps1 -RunSmoke` закрывать запущенный `SpeechClarity.exe` (трей → «Выход»).

## Ключевые инварианты
- Формат аудиобазы: WAV PCM 16-bit, `48000 Hz`, моно, `-16.0 LUFS` (±0.5 дБ).
- DSP-защита от клиппинга: `max(abs(output)) <= 1.0`. В неактивном канале при раздельной подаче — строго нули.
- Отказ от Equalizer APO и любого экспорта/импорта профилей во внешние программы.
- Живой поток без обрывов: выключение обработки — через `set_bypass(True)` (pass-through), а не через остановку потока.
- `RESULTS_DIR` в frozen `.exe` всегда в `%LOCALAPPDATA%\SpeechClarity` (не рядом с exe).
- Держать файлы короткими (< 250 строк при правках/новых модулях).

## Локальная LLM (`lm-studio-worker`)
- Рутинные задачи (фикстуры, черновики `@pytest.mark.parametrize`, тексты UI) делегировать `qwen3.8-9b-distill` (`http://127.0.0.1:1234/v1`, без `embed`-моделей) после `C:\Users\merlinrd\.gemini\skills\lm-studio-worker\ensure-lmstudio.ps1`.
- Тихий fallback на облачную модель запрещён; при ошибке остановить и уведомить пользователя.

## Авто-переход между этапами
- После прохождения Verification Gate этапа: отметить `[x]` в `PLAN.md`, дописать краткую запись в `CHANGELOG.md` и создать новый чат следующего этапа через `ConversationService/CreateConversation` (см. `C:\Users\merlinrd\.gemini\antigravity\builtin\skills\conversations\SKILL.md`) с `projectId = $env:ANTIGRAVITY_PROJECT_ID`, `title = "SpeechClarity — Этап N: ..."`, `tags = ["speechclarity", "stage-N"]` и промптом на выполнение следующего этапа без ожидания подтверждения пользователя.
