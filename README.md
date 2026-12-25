# SpeechClarity

Локальное десктопное приложение для речевой диагностики слуха на русском языке.

**Стек:** PySide6 + pyqtgraph, NumPy, SciPy, sounddevice, Pydantic v2.  
**Экспорт профиля:** JSON, CSV, Equalizer APO, таблица FXSound.

---

## Дисклеймер

Персональный скрининговый инструмент для самопроверки разборчивости речи. Не является медицинским прибором; результаты не заменяют консультацию врача-сурдолога.

---

## Возможности

1. **Калибровка**
   - Чек-лист подготовки (тихая комната, наушники L/R, ~50% громкости, отключение стороннего EQ).
   - Проверка стереоканалов L/R и комфортной громкости (образцы речи и розового шума).
   - Выбор режима: раздельно по ушам или бинаурально, телефонный канал (300–3400 Гц), 6 или 12 лестниц на ухо.
   - Тренировочный раунд без записи в итоговый профиль.

2. **Скрининг в шуме (DIN)**
   - Тройки русских цифр на фоне розового шума для оценки порога разборчивости речи (SRT, дБ SNR).

3. **Частотно-прицельный AX-тест**
   - Целевые полосы: `500`, `1000`, `2000`, `3000`, `4000`, `6000` Гц.
   - Мужской и женский русские голоса (чередование или отдельные лестницы).
   - Защита от угадывания: 25–30% контрольных одинаковых пар.
   - Лимит повторений: не более 1 повтора на пару слов.

4. **Отчёт и экспорт**
   - Речевая аудиограмма (логарифмическая шкала `250 Гц – 8 кГц`).
   - Плеер «До / После» на preview-фрагментах (сравнение «Без коррекции» и «С рассчитанным профилем»).
   - Таблица коррекции Гц → дБ для FXSound.
   - Сохранение в папку `results/` (`hearing_profile_<date>.json`, `hearing_profile_<date>.csv`, `equalizer_apo_<headphones>.txt`, `fxsound_<headphones>.txt`).

---

## Установка и запуск

### Требования

- Python 3.10+ (Windows)
- Виртуальное окружение `.venv`

### Установка зависимостей

```bash
pip install -e ".[all,dev]"
```

### Генерация аудиобазы (при необходимости)

```bash
.venv\Scripts\python.exe tools/generate_dataset.py
```

### Запуск GUI

```bash
.venv\Scripts\python.exe -m speechclarity.ui.main
# или через консольный скрипт
speechclarity
```

### Тестирование и линтинг

**Headless smoke-тест:**

```bash
.venv\Scripts\python.exe tools/cli_smoke.py
```

**Автотесты и линтер:**

```bash
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check src tests tools
```

---

## Структура проекта

```text
SpeechClarity/
├── dataset/                   # Локальная база WAV (48 кГц, моно, -16 LUFS) и manifest.json
├── results/                   # Экспортированные профили JSON/CSV, пресеты APO и таблицы FXSound
├── src/speechclarity/
│   ├── config.py              # Пути и константы DSP/сессий
│   ├── domain/models.py       # Pydantic v2 контракты
│   ├── dsp/                   # Фильтры, розовый шум, микшер и защита от клиппинга
│   ├── audio/                 # AudioBackend, SoundDeviceBackend, FakeAudioBackend
│   ├── core/                  # Лестницы, DIN/AX-сессии, анализатор, симулятор
│   ├── export/                # Экспортёры JSON, CSV, Equalizer APO и FXSound
│   └── ui/                    # PySide6 + pyqtgraph интерфейс (calibration, test, report, main)
├── tools/                     # Генератор аудиобазы и headless CLI smoke-тест
└── tests/                     # Автотесты (domain, dataset, dsp, core, export, ui)
```
