# План разработки SpeechClarity

Нативное десктопное приложение Windows (`PySide6` + `pyqtgraph`, сборка в `.exe` через `PyInstaller`).
Каждый этап выполняется в отдельном чате с автоматическим переходом после прохождения Verification Gate.

## Цель проекта

Калибровать звук таким образом, чтобы использовать минимально возможную громкость и минимизировать нагрузку и вред для слуха за счёт точной индивидуальной настройки частот (раздельно для левого и правого уха).

## Дорожная карта

- [x] **Этап 0. Каркас проекта и контракты**
  - Состав: `.gitignore`, `pyproject.toml`, `PLAN.md`, `GEMINI.md`, `src/speechclarity/config.py`, `src/speechclarity/domain/models.py`, заглушки пакетов, `tests/test_domain_models.py`.
  - Verification Gate: `.venv` создан, `pytest -v` и `ruff check src tests` — 0 ошибок.

- [x] **Этап 1. Словарь и офлайн-генератор аудиобазы**
  - Состав: `tools/generate_dataset.py` (`TTSProvider` + `EdgeTTSProvider` + `SileroTTSProvider`), `tools/stimulus_catalog.json`, конвертация в WAV PCM 16-bit 48 кГц моно, обрезка тишины, нормализация `-16.0 LUFS` (±0.5 дБ), `dataset/manifest.json`, `dataset/preview/`, `tests/test_dataset.py`.
  - Делегирование `lm-studio-worker`: структурирование/расширение русского словаря минимальных пар и псевдослов, выжимка длинных логов пакетной генерации.
  - Verification Gate: база WAV сгенерирована, `tests/test_dataset.py` (формат, частота, моно, LUFS, валидность манифеста) и `ruff check` — зелёные.

- [x] **Этап 2. DSP-движок и аудио-бэкенд**
  - Состав: `src/speechclarity/dsp/` (`filters.py`, `noise.py`, `mixer.py`), `src/speechclarity/audio/` (`backend.py`, `sounddevice_backend.py`, `FakeAudioBackend`), `tests/test_dsp/`.
  - Verification Gate: проверка АЧХ фильтров через FFT, `max(abs(output)) <= 1.0` при +18 дБ на EQ, отсутствие щелчков, 0.0 в неактивном канале, `ruff check`.

- [x] **Этап 3. Логика тестирования и симулятор**
  - Состав: `src/speechclarity/core/` (`staircase.py`, `din_session.py`, `ax_session.py`, `analyzer.py`), симулятор «виртуального слушателя», `tools/cli_smoke.py`, `tests/test_core/`.
  - Делегирование `lm-studio-worker`: черновики `@pytest.mark.parametrize` для `staircase`/`analyzer`, профили «виртуального слушателя».
  - Verification Gate: виртуальный слушатель с заданным провалом (например, 4 кГц) сходится к целевому порогу и укладывается в бюджет шагов, `ruff check`.

- [x] **Этап 4. Экспортёры и контракт коррекции**
  - Состав: `src/speechclarity/export/` (`json_exporter.py`, `csv_exporter.py`, `eq_apo_exporter.py`, таблица FXSound), `tests/test_export/`.
  - Делегирование `lm-studio-worker`: тестовые JSON-фикстуры разных профилей слуха, черновики table-driven тестов.
  - Verification Gate: валидация всех форматов вывода и граничных случаев, `ruff check`.

- [x] **Этап 5. Графический интерфейс (`PySide6` + `pyqtgraph`)**
  - Состав: `src/speechclarity/ui/` (`calibration_view.py`, `test_view.py`, `report_view.py`, `main.py`), `README.md`, UI smoke tests.
  - Делегирование `lm-studio-worker`: русские тексты подсказок, чек-листа и черновик `README.md`.
  - Verification Gate: приложение стартует без ошибок, smoke-тесты создания экранов, полный `pytest` и `ruff check`.

- [x] **Этап 6. Сборка `.exe` и финальная проверка**
  - Состав: `SpeechClarity.spec`, `tools/build_exe.ps1`, включение `dataset/` в дистрибутив.
  - Verification Gate: `dist/SpeechClarity/SpeechClarity.exe` запускается офлайн, видит локальную базу WAV, проходит цикл и сохраняет результаты в `results/`.


## SpeechClarity v2 — Управление звуком (в стиле FXSound) и 4-этапное тестирование

- [x] **Этап 7:** Потоковый DSP-движок (раздельный L/R EQ + Чёткость + Динамическое усиление + Громкость), выравнивание громкости в плеере «До / После» и живой аудиопоток Windows через VB-Cable (`domain/models.py`, `dsp/enhancer.py`, `audio/live_stream.py`, `ui/audio_helpers.py`, тесты).
- [x] **Этап 8:** 4-этапный мастер тестирования (1. Эквалайзер → 2. Чёткость → 3. Динамическое усиление → 4. Громкость + сравнение «До / После» на нескольких мужских и женских фразах + кнопка «Применить настройки»).
- [x] **Этап 9:** Главный экран «Управление звуком» в стиле FXSound (большая кнопка Вкл/Выкл, выбор наушников, 3 ползунка Чёткость/Динамическое усиление/Громкость, наглядный графический эквалайзер с вертикальными ползунками и кривой, текстовая расшифровка профиля, наглядный перенос настроек после теста, автосохранение профиля, пересборка `SpeechClarity.exe` с `-RunSmoke`).

## SpeechClarity v2.1 — Точная раздельная L/R калибровка, речевая доводка шипящих и бережный DSP

- [x] **Этап 10:** Точная L/R математика тонального теста (ISO 226 + единая опора L/R), 2-полосный потоковый WDRC с защитой от перегруза и честные режимы выравнивания превью (`midband`/`peak_loud`, динамический стимул и шипящие).
- [x] **Этап 11:** Движок экспресс-речевой доводки шипящих 4-AFC (`core/speech_tuning_session.py`, подача поверх чернового L/R EQ на тихом уровне / в лёгком шуме, детерминированная коррекция по матрице ошибок с лимитом ±4 дБ).
- [x] **Этап 12:** Гарантированно раздельный L/R эквалайзер (сохранение дельты в режиме `L+R`, индикатор индивидуальности и безопасности громкости) и 5-этапный мастер настройки с речевым Шагом 2 и мгновенным перезапуском превью.
- [x] **Этап 13:** Устранение техдолга (единое чтение `active_enhancer.json`, расширенный `--smoke`), версия `0.2.0`, актуализация `README.md` и финальная сборка `SpeechClarity.exe` с `-RunSmoke`.

## SpeechClarity v2.2 — Минималистичный полностью автоматический тест слуха (без ручных ползунков)

- [x] **Этап 14:** Чистый эталон тестирования и движки автоподбора — режим `bypass` (1-в-1 pass-through без обработки) в `LiveAudioStream`, чистая речь без розового шума по умолчанию на Шаге 2 (`SpeechTuningConfig.pink_noise_snr_db = None`), pure-Python движки автоподбора `ClarityABSession`, `DynamicBoostSession`, `VolumeComfortSession` (`core/auto_tuning.py`) и автотесты.
- [x] **Этап 15:** Минималистичный UI авто-теста (индикатор-лампочка `SignalLampWidget`, экраны Шагов 1–5 без ползунков и таблиц, финал «Было / Стало» + «Применить и включить», автоматический bypass `LiveAudioStream` и сброс параметров в 0 при старте теста), обновление `tests/test_ui/`, `--smoke`, `README.md` и пересборка `dist/SpeechClarity/SpeechClarity.exe`.

## SpeechClarity v2.3 — Авторегулировка громкости звонка

Подробное утверждённое ТЗ вынесено в архивный файл [docs/archive/call_auto_level_tz.md](docs/archive/call_auto_level_tz.md).

- [x] **Этап 16:** DSP, кольцевой буфер, контракты и pure-Python движок авторегулировки звонка (без Qt/Win32): `audio/level_ring.py`, аддитивные правки `dsp/enhancer.py` (`call_trim_db` + 30-мс рампа + двухточечный metering pre/post WDRC при `metering_enabled=True`) и `audio/live_stream.py`, `domain/call_level.py`, `core/speech_level_meter.py`, `core/call_reference.py` (`_prepare_stereo(-6 дБ)`), `core/call_auto_level.py` (2-ступенчатая подстройка, ограничители, адаптивный `bias_db`) и unit-тесты.
- [x] **Этап 17:** Глобальный хоткей, оверлей, интеграция UI/трей, `--smoke` и `.exe`: `ui/hotkey.py` (`GlobalHotkeyManager`, `Win + ~/ё` / скан-код `0x29`, запасные `Ctrl+Alt+ё` / `Pause`, безопасный no-op вне Windows и в `--smoke`/тестах), `ui/call_overlay.py` (`CallAutoLevelOverlay` в Cyan-теме без перехвата фокуса, автосворачивание в «таблетку» через `5 с` в `locked`), `ui/call_mode_controller.py` (плавный возврат `trim → 0` за `350 мс`), минимальные правки `ui/main.py` и `ui/details_view.py`, UI-тесты (`test_call_overlay.py`, `test_call_mode_controller.py`), расширение `run_smoke_cycle()` (`--smoke`), `README.md`, `tools/build_exe.ps1 -RunSmoke`. *(См. секцию «Этап 17» в `docs/archive/call_auto_level_tz.md`.)*
- [x] **Релиз `1.0.0` и аудит:** Актуализация версии `1.0.0` (`pyproject.toml`, `__init__.py`, `README.md`), диагностическое логирование звонков (`core/call_logger.py`), режектор гудков 450 Гц, ожидание речи, единый дефолт `Win + ~/ё` в `HotkeySpec`, потокобезопасность `EnhancerProcessor` и `SoundDeviceLiveStream.set_bypass()`, синхронизация `remeasure()` и `ref_pre_db`, сохранение `call_auto_level.json`/`call_logs/` в `tools/build_exe.ps1 -RunSmoke`, удаление мёртвого кода и архивация старых ТЗ в `docs/archive/`.

## SpeechClarity v3 — Надёжность звука, юзабилити и упрощение архитектуры

Отказ от Equalizer APO и любого экспорта/импорта профилей: единый живой аудиодвижок через VB-Cable + WASAPI, фокус на максимальной простоте и надёжности для пользователя.

- [x] **Этап 18 — Зачистка архитектуры и перенос данных:** удаление старой диагностики (`CalibrationView`, `ReportView`, `din_session`, `ax_session`, `volume_session`, `analyzer`, `simulator`, `staircase`, `eq_curve_widget`, `audiogram_widget`, `tools/cli_smoke.py`), полное удаление `src/speechclarity/export/` и зависимости `pyqtgraph`, разбиение `ui/main.py` (250 строк: вынос `ui/smoke.py`, `ui/tray.py`, `ui/window_wiring.py`), замена хардкодов `"Walker WBT-83"` на единую константу `DEFAULT_HEADPHONES_MODEL` в `config.py`, перенос `RESULTS_DIR` для frozen `.exe` в `%LOCALAPPDATA%\SpeechClarity` с автомиграцией, сокращение `GEMINI.md` и вынос истории в `CHANGELOG.md`.
- [x] **Этап 19 — Надёжный и быстрый живой звук:** приоритет WASAPI + `latency="low"` и автоопределение 44.1/48 кГц в `SoundDeviceLiveStream`, вынос `FakeLiveStream`, реальный выбор выходного устройства (наушников) в профиле и UI, кнопка «Выкл» = `set_bypass(True)` (без тишины), watchdog + автопереподключение Bluetooth, защита от «тишины при выходе» и пункт трея «Аварийно: вернуть звук напрямую».
- [x] **Этап 20 — Главный экран «для людей» и первый запуск:** 3-шаговый мастер первого запуска (VB-Cable → выбор наушников и тест L/R → проверка сигнала), явная кнопка Вкл/Выкл, кнопка/горячая клавиша «Удерживайте — оригинал» (живой A/B bypass), видимая кнопка «Звонок», главный ползунок «Сила коррекции» (0–150%), сценарии («Обычный / Звонки / Фильмы и ТВ / Музыка»), 3 пресета быстрого старта без теста, свёрнутый блок «Тонкая настройка», удаление техжаргона и повышение контраста текста.
- [x] **Этап 21 — Точный и комфортный тест слуха:** фиксация и восстановление системной громкости Windows через `audio/volume.py`, добавление 8000 Гц (7-я полоса EQ), 3–4 ложные пробы тишины (catch trials) со случайной паузой 0.3–0.8 с и мягкой подсказкой, уточнение порога по Хьюсону–Уэстлейку, контрольная перепроверка 1 кГц, половинное усиление без искусственного завала, кнопка «← Назад» в мастере, объединение шагов Чёткость/Динамика в короткое A/B, форма ручного ввода аудиограммы врача в настройках.
- [x] **Этап 22 — Умный режим звонка и финальная сборка:** кнопка «Субтитры» (`Win+Ctrl+L`) на оверлее, автоопределение активного звонка по WASAPI-сессиям (Zoom/Teams/Telegram/Discord/браузер), опциональное шумоподавление речи собеседника (RNNoise при <5% CPU), оптимизация `SpeechClarity.spec` (исключение неиспользуемых модулей Qt) и финальная сборка `tools/build_exe.ps1 -RunSmoke`.
