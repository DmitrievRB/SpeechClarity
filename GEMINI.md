# SpeechClarity — инструкции проекта

Локальное десктопное приложение для речевой диагностики слуха на русском языке (`PySide6` + `pyqtgraph`, сборка в `.exe`). Подробный план: [PLAN.md](PLAN.md), исходное ТЗ: [speechclarity.md](speechclarity.md).

## Карта модулей
- `src/speechclarity/config.py` — пути (`PROJECT_ROOT`, `DATASET_DIR`, `RESULTS_DIR`) и константы DSP/сессий.
- `src/speechclarity/domain/models.py` — Pydantic v2 контракты (`Stimulus`, `Manifest`, `SessionSettings`, `DINTrial`, `AXTrial`, `HearingProfile`).
- `src/speechclarity/dsp/` — чистая математика (`filters.py`, `noise.py`, `mixer.py`), без Qt и звуковой карты.
- `src/speechclarity/audio/` — протокол `AudioBackend`, `sounddevice`-реализация и `FakeAudioBackend`.
- `src/speechclarity/core/` — логика сессий без UI (`staircase.py`, `din_session.py`, `ax_session.py`, `analyzer.py`).
- `src/speechclarity/export/` — экспортёры JSON, CSV, Equalizer APO, таблицы FXSound.
- `src/speechclarity/ui/` — тонкий слой `PySide6` + `pyqtgraph` (`calibration_view.py`, `test_view.py`, `report_view.py`, `main.py`).
- `tools/` — офлайн-утилиты (`generate_dataset.py`, `cli_smoke.py`, `build_exe.ps1`).
- `tests/` — зеркало модулей (`test_domain_models.py`, `test_dataset.py`, `test_dsp/`, `test_core/`, `test_export/`).

## Окружение и команды
- Python venv: `.venv\Scripts\python.exe`
- Тесты: `.venv\Scripts\pytest.exe -v`
- Линтер: `.venv\Scripts\ruff.exe check src tests` (и `tools`, когда появятся скрипты)

## Ключевые инварианты
- Формат аудиобазы: WAV PCM 16-bit, `48000 Hz`, моно, `-16.0 LUFS` (±0.5 дБ).
- DSP-цепочка: `Speech -> Bandpass 300-3400 (opt) -> Peaking EQ -> Fixed Headroom (-18 dBFS) / Auto-Preamp -> Mix with pink noise -> Soft limiter -> L/R pan`.
- Строгая защита от клиппинга: `max(abs(output)) <= 1.0`. В неактивном канале при раздельной подаче — строго нули.
- Базовый режим AX: 6 лестниц на ухо (`500, 1000, 2000, 3000, 4000, 6000 Гц`) с чередованием голосов; `separate_voice_staircases=True` включает 12 лестниц.
- Не менять замороженные модули без явной необходимости; держать файлы короткими (< 250 строк).

## Локальная LLM (`lm-studio-worker`)
- Словари минимальных пар/псевдослов, JSON-фикстуры профилей, черновики `@pytest.mark.parametrize`, тексты UI/`README.md` и выжимку длинных логов делегировать `qwen3.8-9b-distill` (`http://127.0.0.1:1234/v1`, без `embed`-моделей).
- Перед делегированием обязательно запускать `powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\merlinrd\.gemini\skills\lm-studio-worker\ensure-lmstudio.ps1"`.
- Тихий fallback на облачную модель запрещён; при ошибке остановить работу и уведомить пользователя. Весь результат проверять через `pytest` и `ruff`.

## Авто-переход между этапами
- После прохождения Verification Gate этапа: отметить `[x]` в `PLAN.md`, добавить принятые модули в раздел «Замороженные модули» ниже и создать новый чат следующего этапа через `ConversationService/CreateConversation` (см. `C:\Users\merlinrd\.gemini\antigravity\builtin\skills\conversations\SKILL.md`) с `projectId = $env:ANTIGRAVITY_PROJECT_ID`, `title = "SpeechClarity — Этап N: ..."`, `tags = ["speechclarity", "stage-N"]` и промптом на выполнение следующего этапа без ожидания подтверждения пользователя.

## Замороженные модули
- `src/speechclarity/config.py` (Этап 0, дополнено на Этапе 6 — пути с поддержкой `sys.frozen`/`_MEIPASS` и константы DSP/сессий; покрыто `tests/test_config.py`)
- `src/speechclarity/domain/models.py` (Этап 0, дополнено `VolumeTrial`, метриками громкости и на Этапе 7 контрактом `SoundEnhancerSettings` с `from_hearing_profile` и JSON-сохранением `results/active_enhancer.json` — Pydantic v2 контракты; покрыто `tests/test_domain_models.py`)
- `tools/stimulus_catalog.json` и `tools/generate_dataset.py` (Этап 1 — словарь и генератор аудиобазы с `EdgeTTSProvider` и офлайн-фоллбэком `SileroTTSProvider` при HTTP/WS 1006 троттлинге Edge TTS; покрыто `tests/test_dataset.py`)
- `src/speechclarity/dsp/` (`filters.py`, `noise.py`, `mixer.py`) и `src/speechclarity/audio/` (`backend.py`, `fake_backend.py`, `sounddevice_backend.py`, `volume.py`) (Этап 2, дополнено контроллером системной громкости Windows Core Audio через `ctypes` — чистый DSP-движок с защитой от клиппинга, розовым шумом, L/R изоляцией и аудио-бэкендом `FakeAudioBackend`/`SoundDeviceBackend`; покрыто `tests/test_dsp/` и `tests/test_core/test_volume_session.py`)
- `src/speechclarity/core/` (`staircase.py`, `stimuli.py`, `volume_session.py`, `din_session.py`, `ax_session.py`, `analyzer.py`, `simulator.py`) и `tools/cli_smoke.py` (Этап 3, дополнено этапом подбора порога системной громкости — адаптивные лестницы, DIN/AX-протоколы без UI, анализатор профиля, симулятор виртуального слушателя и CLI smoke-тест; покрыто `tests/test_core/`)
- `src/speechclarity/export/` (`__init__.py`, `common.py`, `json_exporter.py`, `csv_exporter.py`, `eq_apo_exporter.py`, `fxsound_exporter.py`) (Этап 4 — экспортёры JSON, CSV, Equalizer APO и таблицы FXSound с защитой Preamp и санитизацией имён файлов; покрыто `tests/test_export/`)
- `src/speechclarity/ui/` (`__init__.py`, `texts.py`, `audio_helpers.py`, `audiogram_widget.py`, `calibration_view.py`, `test_view.py`, `report_view.py`, `main.py`) и `README.md` (Этап 5, дополнено `--smoke` на Этапе 6 — PySide6 + pyqtgraph интерфейс, калибровка, DIN/AX-экран, речевая аудиограмма, плеер До/После, экспорт и документация; покрыто `tests/test_ui/`)
- `SpeechClarity.spec` и `tools/build_exe.ps1` (Этап 6 — сборка PyInstaller `dist/SpeechClarity/SpeechClarity.exe` с включённой аудиобазой `dataset/` и офлайн smoke-проверкой)
- `src/speechclarity/dsp/enhancer.py` (Этап 7 — потоковый thread-safe `EnhancerProcessor` с сохранением `zi`/envelope, раздельный L/R EQ, Чёткость 2.5–6.5 кГц, мягкий компрессор «Динамическое усиление», громкость, `soft_limit` и пакетная `apply_enhancer`; покрыто `tests/test_dsp/test_enhancer.py`)
- `src/speechclarity/audio/live_stream.py` (Этап 7 — протокол `LiveAudioStream`, `SoundDeviceLiveStream` с поиском VB-Cable `CABLE Output`/`VB-Audio`, горячим `update_settings` без перезапуска потока и безопасным fallback, а также `FakeLiveStream`; покрыто `tests/test_audio/test_live_stream.py`)
- `src/speechclarity/ui/audio_helpers.py` (Этап 7 — честное выравнивание RMS «После» к «До» в `render_before_after_audio` и `render_enhancer_preview`, сбалансированное расширение `list_preview_stimuli` мужскими и женскими стимулами; покрыто `tests/test_ui/test_audio_helpers.py`)
- `src/speechclarity/ui/eq_step_widget.py`, `src/speechclarity/ui/enhancer_step_widget.py`, `src/speechclarity/ui/wizard_view.py`, `src/speechclarity/ui/texts.py` (подсказки `WIZARD_*`), интеграция мастера в `src/speechclarity/ui/main.py` и экспорт в `src/speechclarity/ui/__init__.py` (Этап 8 — 4-этапный мастер настройки звука: EQ L/R → Чёткость с RMS match → Динамическое усиление с RMS match → Громкость без RMS match и финальное сравнение До/После на мужских/женских фразах, кнопка «Применить настройки» с сохранением `results/active_enhancer.json`, обновлением `LiveAudioStream` и сигналом `settings_applied`; покрыто `tests/test_ui/test_wizard_view.py`)
- `src/speechclarity/ui/enhancer_summary.py`, `src/speechclarity/ui/eq_curve_widget.py`, `src/speechclarity/ui/preview_bar_widget.py`, `src/speechclarity/ui/sound_control_view.py`, `src/speechclarity/ui/texts.py` (константы `SOUND_CONTROL_*`/`HEADPHONE_PRESETS`/`VBCABLE_FALLBACK_TEXT`), интеграция `SoundControlView` в `src/speechclarity/ui/main.py` (`start_view="sound_control"` в `main()` при сохранении `"calibration"` по умолчанию для legacy-тестов и `--smoke`), экспорт в `src/speechclarity/ui/__init__.py` (Этап 9 — главный экран «Управление звуком» в стиле FXSound, большая кнопка Вкл/Выкл с VB-Cable fallback, 3 ползунка, 6-полосный вертикальный EQ с кривыми L/R на `pyqtgraph` и сигналом `eq_changed = Signal(object, object)` для сохранения `int`-ключей словаря без коэрции Shiboken, русская расшифровка с дельтой от `measured_*`, предпрослушивание «До / После», наглядный перенос результатов из `TuningWizardView`, автосохранение/автозагрузка `results/active_enhancer.json` и финальная сборка `dist/SpeechClarity/SpeechClarity.exe`; покрыто `tests/test_ui/test_sound_control_view.py`)
- `src/speechclarity/core/tone_session.py`, `src/speechclarity/dsp/wdrc.py`, `src/speechclarity/dsp/enhancer.py`, `src/speechclarity/ui/audio_helpers.py` (Этап 10 — психоакустическая поправка `ISO226_OFFSET_DB` и единая L/R опорная медиана в тональном тесте, потоковый 2-полосный LR2 WDRC `<1.5 кГц / >1.5 кГц` с noise-floor гейтом `-64..-52 дБ` и auto-headroom `> +12 дБ`, безопасный потолок `clarity` `+4.0/+2.8 дБ`, режимы выравнивания превью `midband`/`peak_loud`/`rms`/`none`, `build_dynamic_preview_audio` и `list_clarity_stimuli`; покрыто `tests/test_core/test_tone_session.py`, `tests/test_dsp/test_enhancer.py`, `tests/test_ui/test_audio_helpers.py`)
- `src/speechclarity/core/speech_tuning_session.py` (Этап 11 — движок экспресс-речевой доводки согласных/шипящих 4-AFC по полосам `(2000, 3000, 4000, 6000)` Гц поверх чернового раздельного L/R EQ через `apply_enhancer` со строгой изоляцией каналов и детерминированной коррекцией по матрице ошибок с лимитом дельты `[-4.0, +4.0]` дБ и общими границами `[-12.0, +12.0]` дБ; покрыто `tests/test_core/test_speech_tuning_session.py`)
- `src/speechclarity/ui/eq_curve_widget.py`, `src/speechclarity/ui/enhancer_summary.py`, `src/speechclarity/ui/sound_control_view.py`, `src/speechclarity/ui/preview_bar_widget.py`, `src/speechclarity/ui/eq_step_widget.py`, `src/speechclarity/ui/enhancer_step_widget.py`, `src/speechclarity/ui/speech_tuning_step_widget.py`, `src/speechclarity/ui/wizard_view.py`, `src/speechclarity/ui/texts.py`, `src/speechclarity/ui/main.py` (кнопка 5-этапной настройки), `src/speechclarity/ui/__init__.py` (Этап 12 — синхронный сдвиг дельты L/R с клэмпингом в режиме `linked`, индикатор индивидуальности L/R (`max(|L-R|) >= 0.5 дБ`) и безопасности громкости, сквозное стерео в превью, новый виджет `SpeechTuningStepWidget` и 5-этапный мастер с `midband`+шипящими на Шаге 3, `peak_loud`+динамическим стимулом на Шаге 4, `none` на Шаге 5 и мгновенным перезапуском превью; покрыто `tests/test_ui/test_sound_control_view.py` и `tests/test_ui/test_wizard_view.py`)
