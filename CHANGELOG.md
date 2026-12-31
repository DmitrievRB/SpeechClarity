# CHANGELOG — SpeechClarity

История завершённых этапов разработки (перенесена из `GEMINI.md` на Этапе 18).

## SpeechClarity v3 — Надёжность звука, юзабилити и упрощение архитектуры

### Унифицированное автоопределение звонков и адаптивная страховка громкости (2026-12-31)
- `domain/call_level.py`, `audio/call_detector.py`: удалены жёстко зашитые словари `CALL_APP_PROCESSES` и `BROWSER_PROCESSES`; добавлена модель `WatchedCallApp` (`process_name`, `display_name`, `trigger_flow: "capture" | "any"`, `app_dir`) с обратной совместимостью старых `call_auto_level.json`, методом `list_audio_processes()` для получения приложений из аудиомикшера Windows и автоматическим подхватом сервисных подпроцессов из папки приложения (например, `max-service.exe` для `max.exe`, исключая системные каталоги).
- `ui/call_apps_widget.py`, `ui/call_settings_card.py`, `ui/details_view.py`, `ui/window_wiring.py`, `ui/call_mode_controller.py`: добавлен список отслеживаемых приложений в карточке настроек звонка (добавление из аудиомикшера или через «Выбрать .exe…», переключатель режима «Микрофон» / «Любой звук», видимая кнопка «Удалить», автосохранение в `call_auto_level.json`, запуск таймера опроса только при непустом списке и корректное завершение активного автозвонка при удалении приложения).
- `core/speech_level_meter.py`, `core/call_auto_level.py`: добавлено скользящее окно последних `4 с` активной речи и адаптивная страховка в фазе `locked` — плавно снижает усиление (до `4 дБ/с`), если собеседник заметно стал громче или пики упёрлись в потолок, и мягко поднимает (до `2 дБ/с`), если стал сильно тише, не реагируя на обычные интонации и полностью отключаясь после ручной правки `+`/`−`.
- Тесты и сборка: обновлены `tests/test_ui/test_stage22_call_and_rnnoise.py` и `tests/test_core/test_call_auto_level.py` (`ruff` 0 ошибок, `258 passed`, `--smoke` OK, `tools/build_exe.ps1 -RunSmoke` OK).

### Этап 22 — Умный режим звонка и финальная сборка (2026-12-30)
- `ui/live_captions.py`, `ui/call_overlay.py`, `ui/call_mode_controller.py`: добавлена кнопка «Субтитры» (`NoFocus`) на оверлее звонка для вызова живых субтитров Windows (`Win+Ctrl+L` через `SendInput` с безопасным no-op в тестах/`--smoke` и вне Windows).
- `audio/call_detector.py`, `domain/call_level.py`, `ui/call_settings_card.py`, `ui/details_view.py`, `ui/call_mode_controller.py`: добавлено WASAPI-автоопределение активного звонка по аудиосессиям (`Zoom`, `Teams`, `Telegram`, `Discord`, `Skype`, `Slack`, `Webex`, `Viber`, `WhatsApp`, а также браузеры при активном микрофоне `capture`) с дебаунсом, подавлением повторного автооткрытия после ручного закрытия, отображением приложения в подсказке оверлея и переключателем `auto_detect_calls` в настройках.
- `dsp/rnnoise.py`, `domain/models.py`, `dsp/enhancer.py`, `audio/live_stream.py`, `audio/fake_live_stream.py`, `ui/fine_tuning_section.py`, `ui/sound_control_view.py`: добавлено опциональное шумоподавление речи собеседника (`rnnoise_enabled` в `SoundEnhancerSettings`) с поддержкой `pyrnnoise`/нативного `rnnoise.dll` (`48 кГц`), строгим контролем `<5% CPU` с автоотключением при перегрузке, безопасным pass-through fallback и честным выключателем/статусом в интерфейсе.
- `SpeechClarity.spec`: исключены неиспользуемые модули Qt (`QtWebEngine*`, `QtQml`, `QtQuick*`, `QtOpenGL*`, `QtNetwork`, `QtPdf*`, `QtMultimedia*`, `QtTest`, `pyqtgraph`, `opengl32sw.dll`, неиспользуемые плагины/переводы) — размер `PySide6` в `dist/SpeechClarity` уменьшен со 102.45 МБ до 41.38 МБ.
- Тесты и сборка: добавлены `tests/test_dsp/test_rnnoise.py`, `tests/test_ui/test_stage22_call_and_rnnoise.py`, расширен `tests/test_ui/test_call_overlay.py` (`ruff` 0 ошибок, `256 passed`, `--smoke` OK, `tools/build_exe.ps1 -RunSmoke` OK).

### Этап 21 — Точный и комфортный тест слуха (2026-12-30)
- `ui/volume_guard.py`, `ui/wizard_view.py`, `ui/main.py`, `ui/window_wiring.py`: фиксация и безопасное восстановление системной громкости и mute через `audio/volume.py` при старте, завершении и отмене теста слуха (с возвратом при случайном сдвиге во время теста и безопасным no-op в тестах/`--smoke`).
- 7-я полоса **8000 Гц** во всём стеке (`config.py`, `domain/models.py`, `dsp/enhancer.py`, `core/sound_profiles.py`, `core/tone_math.py`, `core/tone_session.py`, `ui/eq_faders_widget.py`, `ui/fine_tuning_section.py`, `ui/enhancer_summary.py`) с безопасной автомиграцией старых 6-полосных профилей JSON (`8000: 0.0`).
- `core/tone_math.py`, `core/tone_session.py` и `ui/test_view.py`: метод Хьюсона–Уэстлейка (up-down 10/5 дБ, критерий 2/3 ascending с фоллбэком 50%), 3–4 ложные пробы тишины (catch trials) со случайной паузой 0.3–0.8 с и мягкой неагрессивной подсказкой, контрольная перепроверка 1 кГц для каждого уха с усреднением и учётом точности в `confidence_score`, чистое половинное усиление (half-gain) от медианы лучшего уха без искусственного завала.
- `core/auto_tuning.py`, `ui/auto_step_widgets.py`, `ui/wizard_view.py`, `ui/smoke.py`: мастер сжат до 4 шагов (объединённое короткое A/B сравнение «Чёткость + Динамика» `ClarityDynamicABSession` / `ClarityDynamicABStepWidget`) и добавлена кнопка «← Назад» между шагами без потери bypass и фиксации громкости.
- `ui/audiogram_entry_card.py` и `ui/details_view.py`: в настройках (внутри `QScrollArea`) добавлена форма ручного ввода аудиограммы врача (дБ HL по 7 частотам для L/R) с живым превью и расчётом half-gain профиля с сохранением выбранного выходного устройства.
- Тесты: обновлены `test_tone_session.py`, `test_domain_models.py`, `test_enhancer.py`, `test_auto_tuning.py`, `test_dataset.py`, `test_sound_control_view.py`, `test_wizard_view.py` и добавлен `tests/test_ui/test_stage21_tone_and_ux.py` (ruff 0 ошибок, 248 passed, `--smoke` OK).

### Этап 20 — Главный экран «для людей» и первый запуск (2026-12-30)
- `ui/first_run_wizard.py` и `ui/first_run_steps.py`: 3-шаговый мастер первого запуска (`FirstRunWizardDialog`: проверка VB-Cable + ссылка на параметры звука Windows → выбор физических наушников и тест L/R → проверка живого сигнала по `feature_ring`), запускается автоматически при отсутствии активного профиля и доступен повторно с главного экрана и из настроек.
- `core/sound_profiles.py` и `domain/models.py`: добавлены поля `onboarding_completed`, `correction_strength_pct` (0–150%), `scenario` (`normal`/`calls`/`movies`/`music`), `preset_id`, 3 пресета быстрого старта без теста («Разборчивая речь», «Мягкий комфорт», «Яркие высокие») и 4 сценария («Обычный», «Звонки», «Фильмы и ТВ», «Музыка»).
- `ui/sound_controls_panel.py`, `ui/fine_tuning_section.py`, `ui/sound_control_view.py`: явная крупная кнопка «Улучшение звука: ВКЛ/ВЫКЛ», кнопка и клавиша `F8` «Удерживайте — оригинал» (живой A/B bypass без перезаписи настроек), видимая кнопка «Звонок» с синхронизацией `CallModeController`, ползунок «Сила коррекции» (0–150%), переключатель сценариев, 3 пресета быстрого старта и свёрнутый по умолчанию блок «Тонкая настройка».
- `ui/theme.py`, `ui/hero_banner_widget.py`, `ui/enhancer_summary.py`: убран техжаргон с главного экрана и повышен контраст текста (`TEXT = #f1f5f9`, `TEXT_MUTED = #cbd5e1`).
- `tests/test_ui/test_stage20_ux.py`: добавлены offscreen-тесты всех сценариев Этапа 20 (все 238 тестов зелёные).

### Этап 19 — Надёжный и быстрый живой звук (2026-12-30)
- `audio/devices.py` и `SoundDeviceLiveStream`: приоритет **WASAPI** (`DirectSound` → `MME` fallback), `latency="low"`, автоопределение частоты дискретизации устройства (`48000` / `44100 Гц`) с пересчётом коэффициентов через `EnhancerProcessor.reconfigure_sample_rate()`.
- `FakeLiveStream` вынесен из `audio/live_stream.py` в `audio/fake_live_stream.py` (с реэкспортом для совместимости).
- В `SoundEnhancerSettings` добавлены `output_device_name` и `output_hostapi`; в `DetailsView` (и `ui/call_settings_card.py`) добавлен реальный выбор физического выходного устройства с сохранением в `active_enhancer.json`, кнопками «Обновить» и «Проверить L / R» и привязкой `SoundDeviceBackend.set_output_device()`.
- Кнопка «Выкл» в `SoundControlView` теперь переводит поток в `set_bypass(True)` (pass-through оригинала без тишины) вместо `stop()`; обновлены тесты `test_sound_control_view.py`.
- `ui/stream_watchdog.py`: каждые 2 секунды проверяет здоровье потока и доступность выбранных наушников, показывает понятный статус при отключении Bluetooth, шлёт однократное уведомление в трее и автоматически переподключает поток с сохранением состояния bypass при возврате устройства.
- `audio/windows_audio.py`, `ui/exit_guard.py` и `ui/tray.py`: защита от «тишины при выходе» (проверка `CABLE Input` как устройства по умолчанию Windows через Core Audio COM, диалог с возвратом на наушники или открытием `ms-settings:sound`) и пункт меню трея «Аварийно: вернуть звук напрямую».

### Этап 18 — Зачистка архитектуры и перенос данных (2026-12-30)
- Удалена старая диагностика и неиспользуемые модули: `CalibrationView`, `ReportView`, `AudiogramWidget`, `EqCurveWidget`, `din_session.py`, `ax_session.py`, `volume_session.py`, `analyzer.py`, `simulator.py`, `staircase.py`, `tools/cli_smoke.py` и соответствующие тесты.
- Полностью удалена папка `src/speechclarity/export/` и зависимость `pyqtgraph` из `pyproject.toml` (проект больше не экспортирует/импортирует профили во внешние программы).
- `ReplayLimitExceededError` перенесён напрямую в `core/speech_tuning_session.py`.
- `ui/main.py` разбит (< 250 строк): `run_smoke_cycle` вынесен в `ui/smoke.py`, управление треем — в `ui/tray.py`; `MainWindow` всегда стартует на `SoundControlView` и содержит только `SoundControlView`, `TuningWizardView`, `DetailsView`.
- Удалён хардкод `"Walker WBT-83"` из исходников; добавлена единая константа `DEFAULT_HEADPHONES_MODEL = "Наушники не выбраны"` в `config.py`.
- `RESULTS_DIR` для собранного `.exe` перенесён в `%LOCALAPPDATA%\SpeechClarity` с безопасной одноразовой миграцией `migrate_legacy_results()` из `exe_dir/results/`.
- `tools/build_exe.ps1 -RunSmoke` переключён на проверку `active_enhancer.json` и `call_auto_level.json` во временной папке `--results-dir`.
- `GEMINI.md` сокращён до компактной карты и инвариантов.

## История ранних этапов (0–17 / релиз 1.0.0)

- **Этап 0:** каркас проекта (`config.py`, `domain/models.py`, Pydantic v2 контракты).
- **Этап 1:** словарь и офлайн-генератор аудиобазы (`tools/stimulus_catalog.json`, `tools/generate_dataset.py` с Edge TTS и офлайн-фоллбэком Silero TTS, WAV PCM 16-bit 48 кГц моно, `-16.0 LUFS`).
- **Этап 2:** чистый DSP-движок (`dsp/filters.py`, `dsp/noise.py`, `dsp/mixer.py`), `audio/` (`backend.py`, `fake_backend.py`, `sounddevice_backend.py`, `volume.py`).
- **Этап 3:** адаптивные лестницы и протоколы тестирования (позже архивированы/удалены на Этапе 18, кроме `tone_session.py` и `stimuli.py`).
- **Этап 4:** экспортёры JSON/CSV/Equalizer APO/FXSound (удалены на Этапе 18).
- **Этап 5–6:** первичный PySide6 GUI и сборка PyInstaller `SpeechClarity.spec` / `tools/build_exe.ps1`.
- **Этап 7:** потоковый thread-safe `dsp/enhancer.py`, `audio/live_stream.py` (VB-Cable) и `SoundEnhancerSettings`.
- **Этап 8–9:** мастер настройки и главный экран `SoundControlView` в стиле FXSound.
- **Этап 10:** `ISO226_OFFSET_DB` и единая опора L/R в `core/tone_session.py`, 2-полосный потоковый WDRC `dsp/wdrc.py`, режимы выравнивания превью `midband`/`peak_loud`/`rms`/`none`.
- **Этап 11–13:** экспресс-речевая доводка шипящих 4-AFC `core/speech_tuning_session.py`, 5-этапный мастер, единое чтение `active_enhancer.json`.
- **Этап 14–15:** режим `set_bypass(bool)` в `LiveAudioStream`, чистая речь без шума по умолчанию на Шаге 2, движки автоподбора `core/auto_tuning.py`, минималистичный авто-тест без ползунков и таблиц (`SignalLampWidget`, `auto_step_widgets.py`, `wizard_done_widget.py`, `test_view.py` с `minimal=True`).
- **Этап 16–17 / релиз `1.0.0`:** авторегулировка громкости звонка (`audio/level_ring.py`, `domain/call_level.py`, `core/speech_level_meter.py`, `core/call_reference.py`, `core/call_auto_level.py`, `core/call_logger.py`, `ui/hotkey.py`, `ui/call_overlay.py`, `ui/call_mode_controller.py`, карточка в `ui/details_view.py`).
