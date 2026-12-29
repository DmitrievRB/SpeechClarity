# ТЗ v3: «Авторегулировка громкости звонка» (SpeechClarity)

Утверждённая спецификация. Разбита на независимые секции — для экономии контекста читайте только раздел текущего этапа.

## Инварианты и UX

- **Хоткей по умолчанию:** `Left Alt + ~/ё` (скан-код `0x29`, регистрация на поток `hwnd=0`, фильтр `VK_LMENU`, запасные `Ctrl+Alt+ё` / `Pause`, опциональный `mask_key` `0xE8` при активации меню). Независим от RU/EN раскладки, работает из трея и при `--minimized`.
- **Относительный сдвиг:** звонок применяет `call_trim_db` поверх `base_volume_db` (старт `0.0 дБ` — без скачка громкости). `results/active_enhancer.json` **никогда не перезаписывается**.
- **2-ступенчатая подстройка:**
  - `listening` («Слушаю собеседника…») → сбор подтверждённой речи (гудки, тишина, шум и щелчки игнорируются).
  - `provisional` («Подстраиваю громкость…») → при `1.5 с` речи применяется **70%** расчётной поправки (защита от громкого «Алло!»), скорость `≤ 12 дБ/с`.
  - `locked` («Громкость подобрана») → при `4.5 с` речи (или по таймауту `10 с` при `≥ 1.5 с` речи) применяется **100%** и уровень жёстко фиксируется. При `confidence < 0.5` к `10 с` — поправка не применяется («Речь не распознана — подправьте вручную»).
- **Приоритет руки:** кнопки «− Тише» / «Громче +» (шаг `1.5 дБ`) и колесо мыши над оверлеем в любой активной фазе мгновенно переводят сессию в `locked`. Кнопка «Перемерить» перезапускает `listening` от текущего уровня (смена абонента в очереди Mango Office Center).
- **Выключенная обработка:** при `not settings.enabled` или остановленном `live_stream` оверлей показывает «Обработка звука выключена» и кнопку «Включить обработку» в 1 клик (логика остановки потока в `SoundControlView` не ломается).
- **Отображение:** компактная приглушённая подпись `+X.X дБ` рядом с кнопками + подробный tooltip. Автосворачивание в «таблетку» через `5 с` в `locked` (если курсор не над оверлеем).
- **Ограничения:** 0% DSP-оверхеда вне звонка (`metering_enabled=False`), без новых зависимостей в `pyproject.toml`, файлы `< 250` строк.
- **Целевой софтфон:** **Mango Office Center** (гудки `425 Гц` и WebRTC/SIP отсекаются полосой `900–3400 Гц`; критично не перехватывать фокус из окна оператора).

---

## Этап 16 — DSP, кольцевой буфер, контракты и pure-Python движок (без Qt/Win32)

> Замороженные модули (`enhancer.py`, `live_stream.py`) меняются **строго аддитивно**. `domain/models.py` не трогаем.

### 16.1. `src/speechclarity/audio/level_ring.py` (новый)
- `BlockFeatureRing(capacity: int = 1024)` на предвыделенных `np.float32` массивах: `pre_energy`, `speech_band_energy`, `post_energy`, `post_peak`, `dt_sec`.
- SPSC без локов и аллокаций в колбэке: запись 5 скаляров + инкремент монотонного `write_index`.
- `read_since(idx) -> tuple[np.ndarray/BlockFeatures, int, bool]`: пост-проверка `write_index - idx <= capacity` **после** копирования (защита от torn read); при отставании возвращает `overrun=True` и актуальные последние данные.

### 16.2. `src/speechclarity/dsp/enhancer.py` (аддитивно)
- `set_call_trim_db(db: float)` и свойство `call_trim_db`: атомарное обновление цели **без** вызова `_compile_filters()`.
- Анти-zipper линейная по-сэмпловая рампа `30 мс` для `call_trim` (предвыделенный буфер). В `__init__()` и `reset()` `current_trim_gain = target_trim_gain` → 100% совместимость с batch `apply_enhancer` и существующими тестами.
- `set_metering_enabled(enabled: bool)` и свойство `feature_ring: BlockFeatureRing`. При `False` (по умолчанию вне звонка) ни фильтр `900–3400 Гц`, ни запись в кольцо не выполняются.
- **Точка A (pre-WDRC, входной стереосигнал до EQ/WDRC):**
  - `pre_energy = 0.5 * (mean(L²) + mean(R²))`
  - `speech_band_energy = mean(bp_900_3400(0.5 * (L + R))²)` (2-й порядок Butterworth SOS `900–3400 Гц`, сохраняется `zi`).
- **Точка B (post-WDRC, до `volume_db` и `call_trim_db`):**
  - `post_energy = 0.5 * (mean(L²) + mean(R²))`
  - `post_peak = max(max(|L|), max(|R|))`
- В `process()` итоговое усиление: `total_db = clamp(settings.volume_db + call_trim_db, -18.0, +12.0)` (через рампу `call_trim`) до `soft_limit`. При `call_trim_db == 0.0` вывод совпадает с прежним поведением.

### 16.3. `src/speechclarity/audio/live_stream.py` (аддитивно)
- В `LiveAudioStream`, `SoundDeviceLiveStream`, `FakeLiveStream`: `set_call_trim_db(db: float)`, `set_metering_enabled(enabled: bool)`, свойство `feature_ring -> BlockFeatureRing | None`.
- В `set_bypass(True)` — принудительно `set_call_trim_db(0.0)` и `set_metering_enabled(False)`.
- В `FakeLiveStream` — хелпер инъекции тестовых `BlockFeature`-кадров в кольцо.

### 16.4. `src/speechclarity/domain/call_level.py` (новый)
- `CALL_AUTO_LEVEL_FILENAME = "call_auto_level.json"`.
- Pydantic v2 модели:
  - `HotkeySpec` (по умолчанию `modifiers=("alt",)`, `scancode=0x29`, `left_alt_only=True`, `mask_key=False`, `label="Left Alt + ~/ё"`).
  - `CallRecord(timestamp, active_level_db, auto_trim_db, final_trim_db, active_sec)` (кольцевая история, не более 30 записей).
  - `CallAutoLevelProfile`: `schema_version=1`, `bias_db ∈ [-10.0, +10.0]` (`0.0`), `learned_calls >= 0` (`0`), `k ∈ [0.5, 1.0]` (`1.0`), `enhancer_fingerprint: str | None = None`, `ref_pre_db: float | None = None`, `hotkey: HotkeySpec`, `provisional_fraction=0.7`, `provisional_active_sec=1.5`, `lock_active_sec=4.5`, `max_wall_sec=10.0`, `history: list[CallRecord]`, `overlay_pos: tuple[int, int] | None = None`.
- `save_json(path)` и `load_call_level_profile(path) -> tuple[CallAutoLevelProfile, bool, str | None]` (при битом JSON — дефолт + предупреждение).

### 16.5. `src/speechclarity/core/speech_level_meter.py` (новый)
- Вход: пакет кадров `(pre_energy, speech_band_energy, post_energy, post_peak, dt_sec)`.
- **Адаптивный шумовой пол:** 10-й перцентиль кадровых dB за скользящее окно `3.0 с` (экспоненциальное сглаживание, старт `-70.0 dBFS`), раздельно для `pre_noise_db` и `post_noise_db`.
- **Активный кадр (pre-WDRC):** `pre_db > max(pre_noise_db + 10.0, -55.0)` И `speech_band_ratio = speech_band_energy / max(pre_energy, 1e-12) >= 0.06` (гудки `425` и `440+480 Гц` дают `< 0.03`, речь `0.15–0.85`). Hangover `200 мс` (ITU-T P.56).
- **Модуляция речи (окно `0.8 с`, pre-WDRC):** засчитывать окно, если `≥ 30%` активных кадров И `std(pre_db) >= 3.5 дБ`.
- **Активный уровень `L_act` (post-WDRC):** `10 * log10(max(mean(post_energy_trimmed), 1e-12))` по засчитанным активным кадрам после отбрасывания верхних `5%` (защита от кликов/уведомлений).
- Выход: `MeterSnapshot(active_sec, wall_sec, active_level_db, post_noise_db, peak_p99_db, confidence, is_speech_now)` (`peak_p99_db` — 99-й перцентиль `20*log10(post_peak)` по засчитанным кадрам; `confidence ∈ [0.0, 1.0]`).

### 16.6. `src/speechclarity/core/call_reference.py` (новый)
- `DEFAULT_FALLBACK_REF_PRE_DB = -22.0` (если `repository is None`).
- `compute_enhancer_fingerprint(settings) -> str`: SHA-256 от `(eq_left_db, eq_right_db, clarity, dynamic_boost)`.
- `compute_reference_level_db(repository, settings) -> float`: пул 6–8 стимулов (поровну М/Ж, по аналогии с `_select_alternating_pool`), **обязательно** через `_prepare_stereo(mono, sr)` (`headroom_dbfs = -6.0`, как в `VolumeComfortSession` — иначе ошибка `+6 дБ`!), затем `apply_enhancer(..., settings.model_copy(update={"enabled": True, "volume_db": 0.0}))` и `SpeechLevelMeter` (блок `512`). При смене профиля `bias_db` сохраняется.

### 16.7. `src/speechclarity/core/call_auto_level.py` (новый)
- Машина состояний: `idle → listening → provisional → locked → idle` (+ `remeasure() → listening` из любой активной фазы). Время только из `dt_sec` (без `time.monotonic()`).
- Методы: `start_call(base_volume_db)`, `push_frames(frames) -> TrimUpdate`, `user_adjust(step_db) -> TrimUpdate`, `remeasure() -> TrimUpdate`, `end_call() -> CallSummary`.
- **Расчёт поправки:**
  - `raw_trim = (ref_pre_db - L_act) + bias_db`
  - `peak_cap = -1.8 - (peak_p99_db + base_volume_db)` (ниже колена `soft_limit = 0.85` / `-1.41 dBFS`)
  - `noise_cap = max(0.0, -50.0 - (post_noise_db + base_volume_db))` (применяется **только** при `raw_trim > 0`)
  - `trim_min = max(-18.0, -18.0 - base_volume_db)`, `trim_max = min(+15.0, +12.0 - base_volume_db)`
  - `bounded = min(raw_trim, peak_cap, noise_cap)` при `raw_trim > 0`, иначе `min(raw_trim, peak_cap)`
  - `target_trim = clamp(round(bounded * 2) / 2, trim_min, trim_max)`; вернуть `limit_reason: Literal[None, "peak", "noise", "range"]`.
- **Слью-лимит:** автоизменения `≤ 12 дБ/с`; ручные шаги (`±1.5 дБ`) применяются сразу (с 30-мс анти-zipper рампой в DSP) и мгновенно фиксируют фазу `locked`.
- **Адаптивное обучение при `end_call()`:** если `active_sec >= 8.0` и была ручная правка (и `auto_reference_trim` вычислен): `delta = final_trim - auto_reference_trim`; `alpha = 0.5` при `learned_calls < 3`, далее `0.3`; `bias_db = clamp(round(bias_db + alpha * delta, 2), -10.0, +10.0)`; `learned_calls += 1`; добавить `CallRecord` в историю (≤ 30).

### 16.8. Тесты и Verification Gate Этапа 16
- `tests/test_audio/test_level_ring.py`: порядок, чтение раз в `50 мс` без потерь, `overrun`, защита от torn read.
- `tests/test_dsp/test_enhancer.py` (дополнить): `call_trim_db=0` без изменений; `set_call_trim_db` не вызывает `_compile_filters`; 30-мс рампа; `metering_enabled=False` не пишет в кольцо; калибровка pre/post по синусоиде.
- `tests/test_core/test_speech_level_meter.py`: тишина, розовый шум, гудки `425 Гц` (0.8/3.2 с) и `440+480 Гц`, фон `50 Гц` → `active_sec == 0`; речь (АМ 4 Гц и WAV из `dataset/`, включая WDRC `dynamic_boost=10`) → `|L_act - истинный| <= 1.0 дБ`; устойчивость к щелчкам.
- `tests/test_core/test_call_reference.py`: соответствие `VolumeComfortSession` (`-6 дБ` headroom), стабильность fingerprint, fallback при `repository=None`.
- `tests/test_core/test_call_auto_level.py`: тихий/громкий абонент (`±1.5 дБ`), `70% → 100%` (вкл. громкое «Алло!»), ручная фиксация до `locked`, `remeasure`, ограничители по пику/шуму/диапазону, слью `≤ 12 дБ/с`, обучение `bias_db` (`0.5 → 0.3`, кап `±10 дБ`), битый JSON.
- Gate: `.venv\Scripts\pytest.exe -v` и `.venv\Scripts\ruff.exe check src tests tools` — код `0`.

---

## Этап 17 — Глобальный хоткей, оверлей, интеграция UI/трей, `--smoke` и `.exe`

- `src/speechclarity/ui/hotkey.py`: `GlobalHotkeyManager(QObject)` на `ctypes` + `QAbstractNativeEventFilter` (`RegisterHotKey(0, id, MOD_ALT | MOD_NOREPEAT, vk)`, `vk = MapVirtualKeyW(0x29, MAPVK_VSC_TO_VK) or 0xC0`, фильтр `VK_LMENU`, опциональный `mask_key` `SendInput` keyup `0xE8`, запасные `Ctrl+Alt+ё` / `Pause`, безопасный `no-op` вне Windows / в `--smoke` / в тестах).
- `src/speechclarity/ui/call_overlay.py`: `CallAutoLevelOverlay(QWidget)` в Cyan-теме (`Tool | WindowStaysOnTopHint | FramelessWindowHint | WindowDoesNotAcceptFocus` + `WA_ShowWithoutActivating`), `SignalLampWidget`, полоска уровня речи, «− Тише» / «Громче +», колесо мыши `±1.5 дБ`, приглушённый `+X.X дБ` + tooltip, «Перемерить», «×», баннер «Включить обработку», перетаскивание с сохранением `overlay_pos`, сворачивание в «таблетку» через `5 с` в `locked`.
- `src/speechclarity/ui/call_mode_controller.py`: владеет профилем, сессией, оверлеем, хоткеем, `QTimer(50 мс)` (только во время звонка), фоновым пересчётом `ref_pre_db`, плавным возвратом `trim → 0` (`~350 мс`, мгновенная рампа `30 мс` при выходе / открытии мастера).
- Минимальные правки `ui/main.py` (подключение контроллера, пункт трея «Звонок (Alt + ё)», завершение звонка в `open_tuning_wizard`, `closeEvent`, выключении питания) и `ui/details_view.py` (карточка «Авторегулировка звонка»: хоткей, статус обучения, «Сбросить обучение»).
- UI-тесты (`test_call_overlay.py`, `test_call_mode_controller.py`), расширение `run_smoke_cycle()` (`--smoke`), `README.md`, `tools/build_exe.ps1 -RunSmoke`.
- Ручная проверка: `Left Alt + ~/ё` в **Mango Office Center**, 1С, Блокноте, браузере (нет активации меню / перехвата фокуса), реальные звонки, уведомление Windows во время замера.

---

## Фаза 2 (Этап 18 — после обкатки MVP)

- `src/speechclarity/audio/session_monitor.py` (`ctypes`: `IAudioSessionManager2` + `IAudioMeterInformation` по образцу `audio/volume.py`).
- Приоритетный белый список: **Mango Office Center / Mango Talker** (`MangoTalker*`, `MangoOffice*`, `ContactCenter*`, браузерный WebRTC-клиент Mango), затем MicroSIP, Zoiper, 3CX, Teams, Telegram, WhatsApp, Zoom.
- Гейт замера по активной сессии софтфона, опциональная подсказка «Начался звонок?» / автовыход через `5 с` неактивности, автофиттинг `k ∈ [0.6, 1.0]` при `≥ 8` звонках.
