# `plate_vision` — Модульный детектор ориентации и нарезки чипов на пластинах

> **Ветка `feat/falcon-temp-preview`:** содержит временную прослойку `tools/falcon_camera.py` и скрипт живого предпросмотра `tools/run_falcon_preview.py` для проверки алгоритма напрямую на камере **SENSING Falcon (NextVPU)** с отображением картинки и результатов распознавания в реальном времени.

Библиотека предназначена для высокоскоростного определения ориентации (положения ключа: `0` — `TOP_LEFT`, `1` — `TOP_RIGHT`, `2` — `BOTTOM_LEFT`, `3` — `BOTTOM_RIGHT`) и извлечения выровненных вырезок чипов на медных пластинах с матрицей тёмных чипов произвольного размера (от $2 \times 2$ до $12 \times 30$).

Алгоритм устойчив к перспективным искажениям при съёмке под углом, неравномерному освещению, бликам на меди и пропущенным/засвеченным чипам. Пакет спроектирован так, чтобы работать как самостоятельно на Python, так и в роли субмодуля/воркера в составе более крупной системы (например, C++/Qt-монолита автоматизации линии).

---

## 1. Быстрый старт с камерой SENSING Falcon (живое видео + распознавание)

### Как камера связана с основным алгоритмом
Основная библиотека `src/plate_vision/` **не зависит от конкретной камеры** и принимает на вход обычный массив `np.ndarray`. Связку выполняет скрипт `tools/run_falcon_preview.py`:
1. `FalconCamera` (`tools/falcon_camera.py`) открывает камеру через `falcon_sdk`, берёт самый свежий кадр из очереди событий и декодирует его из `NV12` в `BGR`.
2. Кадр передаётся в `PlateOrientationPipeline(DetectorConfig(image_format="bgr")).detect_detailed(frame)`.
3. В окне `OpenCV` отображается живая картинка с наложенными результатами:
   * синяя рамка — найденная область пластины (ROI);
   * зелёные точки — центры найденных чипов;
   * красные точки — найденные углы-ключи;
   * верхняя панель — итоговый угол (`KEY`), уверенность (`conf`), размер сетки (`Grid`), время алгоритма (`Algo ms`) и `FPS`.

### Где должен лежать SDK (`falcon_sdk.*.so`)
Прослойка `tools/falcon_camera.py` автоматически ищет скомпилированный модуль `falcon_sdk.*.so` в следующем порядке приоритета:
1. Явный путь из аргумента командной строки `--sdk-dir /путь/к/build`.
2. Переменная окружения `FALCON_SDK_DIR`.
3. Стандартный путь установки на стенде: `~/camera_util/sdk/repo/build`.
4. Локальный путь `<корень_репозитория>/sdk/repo/build`.
5. Текущая рабочая директория (`cwd`).

> **Важно (версия Python / ABI):** бинарный файл `falcon_sdk.cpython-3XX-*.so` работает **только** с той же минорной версией Python, под которую он был собран (как правило, в окружении `~/camera_util/venv`). Запускайте `run_falcon_preview.py` именно тем интерпретатором, из которого ранее работал `falcon_capture.py`.

### Установка пакета в окружение камеры
Из корня репозитория `rp-opencv-plate-vision`:

```bash
# Устанавливаем plate_vision в существующий venv камеры в режиме редактирования
~/camera_util/venv/bin/pip install -e .

# Опционально: если версия Python 3.11 / 3.12 и нужно ускорение Numba
~/camera_util/venv/bin/pip install -e ".[fast]"
```

### Режимы запуска с камеры Falcon

```bash
# 1. Основной режим: живое видео + распознавание пластины и ключей в реальном времени
~/camera_util/venv/bin/python tools/run_falcon_preview.py

# 2. Чистый предпросмотр без детектора (проверка камеры, фокуса и света)
~/camera_util/venv/bin/python tools/run_falcon_preview.py --no-detect

# 3. Явное указание папки с falcon_sdk.*.so (если SDK лежит не в ~/camera_util/sdk/repo/build)
~/camera_util/venv/bin/python tools/run_falcon_preview.py --sdk-dir /path/to/sdk/repo/build

# 4. Настройка масштаба окна предпросмотра и папки для сохранения кадров
~/camera_util/venv/bin/python tools/run_falcon_preview.py --preview-scale 0.5 --save-dir debug_frames
```

Также путь к SDK можно задать один раз через переменную окружения:
```bash
export FALCON_SDK_DIR=/path/to/sdk/repo/build
~/camera_util/venv/bin/python tools/run_falcon_preview.py
```

### Управление во время работы (горячие клавиши в окне предпросмотра)

| Клавиша | Действие |
| :--- | :--- |
| **`d`** | Включить / поставить на паузу распознавание (`RAW PREVIEW` ↔ `DETECTION`) |
| **`s`** | Сохранить текущий **чистый** кадр (без нарисованных рамок) в папку `--save-dir` (по умолчанию `debug_frames/`) |
| **`q`** или **`ESC`** | Штатно остановить поток камеры (`nvpfm.stop()`) и закрыть окно |

### Частые проблемы при запуске с Falcon
* **`Не удалось импортировать falcon_sdk`:** проверьте наличие `falcon_sdk.*.so` в `~/camera_util/sdk/repo/build` (или передайте `--sdk-dir`) и сверьте версию Python (`~/camera_util/venv/bin/python --version` должна совпадать с `cpython-3XX` в имени `.so`).
* **Ошибка `cv2.imshow` (GTK / Qt / headless):** убедитесь, что в `venv` установлен `opencv-python`, а не `opencv-python-headless`. При запуске по SSH требуется активная графическая сессия (`echo $DISPLAY`) или проброс X11 (`ssh -X`).
* **Камера не найдена за 15 с:** проверьте USB-подключение и права доступа к USB-устройству (или убедитесь, что предыдущий процесс не остался висеть в фоне).

---

## 2. Архитектура и структура кода

Код разделён на два независимых слоя — **чистую математику (`math/`)** без зависимости от OpenCV и **пиксельную обработку (`cv/`)**, объединённые единым фасадом **`PlateOrientationPipeline`**. Временная обвязка камеры вынесена в `tools/` и не затрагивает ядро библиотеки:

```text
plate_vision/
├── pyproject.toml
├── .gitignore
├── .gitattributes
├── src/plate_vision/
│   ├── __init__.py          # Публичный API пакета
│   ├── types.py             # Конфигурация (DetectorConfig) и DTO (GridResult, ChipCrop, DetectionReport)
│   ├── interfaces.py        # Контракты (Protocol): IKeyAnalyzer, ProbeFn, ProberFactory
│   ├── pipeline.py          # Фасад PlateOrientationPipeline (склейка Шагов 0–4)
│   ├── math/                # ЧИСТАЯ МАТЕМАТИКА (ноль импортов cv2!)
│   │   ├── geometry.py      # Пересечение 4 граней, идеальные углы, расчёт вершин кропа
│   │   ├── lattice.py       # Циркулярная оценка угла и фазы, BFS-кластеризация, расширение сетки
│   │   └── voting.py        # Медианный стек углов и голосование чипов
│   └── cv/                  # ОБРАБОТКА ИЗОБРАЖЕНИЙ (OpenCV + опционально Numba)
│       ├── kernels.py       # JIT-ядра Numba (Z-score, трассировка лучей, интегральные патчи)
│       ├── preprocess.py    # Конвертация в Grayscale, ресайз, пул буферов (BufferPool)
│       ├── roi.py           # Шаг 1: сегментация области пластины (PlateRoiSegmenter)
│       ├── blobs.py         # Шаг 2: 3-масштабный Z-score и поиск кандидатов (ChipBlobExtractor)
│       ├── prober.py        # Локальное зондирование ячеек и медианный шаблон чипа
│       ├── cropper.py       # Нарезка выровненных патчей чипов (extract_crops_from_grid)
│       └── key_analyzer.py  # Шаг 4: OpenCV-реализация IKeyAnalyzer (OpenCvKeyAnalyzer)
├── tools/                   # Временная прослойка и утилиты запуска (вне основного пакета)
│   ├── falcon_camera.py     # Адаптер одной камеры SENSING Falcon (NV12 -> BGR)
│   └── run_falcon_preview.py# Живой предпросмотр + наложение результатов plate_vision
└── tests/
    ├── test_lattice_math.py # Unit-тесты геометрии/сетки + тест-охранник на отсутствие cv2 в math/
    └── test_golden_frames.py# Интеграционные и эталонные тесты
```

**Ключевые архитектурные принципы:**
* **Изоляция математики:** слой `math/` не импортирует `cv2` (это контролируется автоматическим тестом `test_math_layer_has_no_cv2_imports`), что позволяет тестировать геометрию на синтетических точках и при необходимости 1-в-1 перенести её на C++.
* **Инверсия зависимостей в Шаге 3:** `math/lattice.py` управляет расширением сетки, вызывая локальную проверку картинки через колбэк `ProbeFn`.
* **Сменный Шаг 4 (`IKeyAnalyzer`):** анализ ключа отделён интерфейсом — классический `OpenCvKeyAnalyzer` можно заменить на нейросеть (например, `YOLO11n-cls` / `YOLO11n`) без изменения Шагов 1–3.

---

## 3. Как работают алгоритмы (пайплайн Шагов 0–4)

### Шаг 0. Подготовка кадра (`cv/preprocess.py`)
* Входное изображение приводится к одноканальному виду (`uint8 Grayscale`) с учётом `image_format` (`auto`, `mono`, `bgr`, `rgb`) и масштабируется так, чтобы длинная сторона не превышала `working_max_side` (по умолчанию `1024 px`).
* При заданном `expected_size=(W, H)` коэффициенты масштабирования предрассчитываются один раз. Исходный полноразмерный кадр сохраняется для Шага 4 и нарезки кропов.
* `BufferPool` переиспользует выделенные 2D-массивы между кадрами, снижая нагрузку на сборщик мусора.

### Шаг 1. Сегментация ROI пластины (`cv/roi.py`)
1. Рабочий кадр сжимается в 4 раза ($ds = 4$).
2. Вычисляется морфологический градиент (`MORPH_GRADIENT`) и усредняется коробочным фильтром (`boxFilter`) — формируется карта плотности перепадов яркости.
3. Порог Оцу ($0.55 \cdot T_{\text{Otsu}}$) и морфологическое закрытие (`MORPH_CLOSE`) объединяют чипы в связное пятно; выбирается крупнейший контур с запасом $+4\%$ по краям.
4. При `track_roi=True` в боевом режиме используется область с предыдущего кадра с автоматическим откатом на полный поиск при потере пластины.

### Шаг 2. Многомасштабный Z-score и поиск кандидатов (`cv/blobs.py`, `cv/kernels.py`)
1. Внутри ROI вычисляется локальная Z-score нормализация на трёх масштабах окон ($0.6$, $1.0$ и $1.75$ от базового размера) через `boxFilter` и `sqrBoxFilter`, после чего берётся попиксельный минимум трёх карт (при наличии `numba` объединение выполняется за один проход в `fuse_3_zscores_u8_njit`).
2. Выполняется бинаризация по трём множителям порога Оцу (`0.76`, `0.88`, `1.00`).
3. Контуры фильтруются по площади, компактности ($4\pi A / P^2$), соотношению сторон ($\le 1.38$) и однородности размера относительно медианы ($\pm 42\%$). Выбирается порог, давший максимум однородных кандидатов.

### Шаг 3. Построение и реконструкция сетки (`math/lattice.py`, `cv/prober.py`)
1. **Оценка угла и шага:** по векторам к ближайшим соседям вычисляется угол решётки $\theta \in [-45^\circ, 45^\circ]$ и медианные шаги $s_h, s_v$ вдоль ортогональных осей.
2. **Кластеризация:** кандидаты проецируются в целочисленные индексы $(i, j)$, после чего поиск в ширину (BFS) выделяет крупнейший связный кластер, отсекая шум.
3. **Проективное предсказание (`perspective_pred`):** при доборе пропусков и расширении границ координаты узла предсказываются по двум последовательным соседям вдоль оси:
   $$P_i = 2 P_{i-1} - P_{i-2}$$
   что компенсирует перспективное сжатие шага на длинных пластинах.
4. **Расширение и мягкий добор:** сетка итеративно расширяется по строкам/столбцам при заполнении линии не менее `line_fill_ratio` ($45\%$). Для внутренних пропусков снижаются пороги контраста/компактности и дополнительно применяется `cv2.matchTemplate` по медианному шаблону чипа.

### Шаг 4. Субпиксельные грани и голосование ключей (`cv/key_analyzer.py`, `math/geometry.py`, `math/voting.py`)
1. Из подтверждённых узлов равномерно выбирается `sample_ratio` ($45\%$, но не менее `min_sample_chips = 7`) чипов.
2. На полноразмерном кадре из центра каждого чипа выпускаются лучи по 4 сторонам; по пику градиента с параболической субпиксельной интерполяцией и регрессией Хьюбера (`cv2.fitLine(..., DIST_HUBER)`) находятся 4 прямые граней, а их пересечения дают точные углы чипа.
3. Вокруг 4 углов вырезаются и зеркально совмещаются нормализованные патчи (через интегральное изображение в Numba или `boxFilter` в NumPy-fallback).
4. Берётся попиксельная медиана по всем чипам (`compute_median_corner_stack`), после чего выбирается угол с максимальным $L_1$-отклонением от медианы трёх остальных углов.

---

## 4. Какие алгоритмические проблемы исправлены при рефакторинге

1. **Устранён разрыв угла решётки около $\pm 45^\circ$ (`math/lattice.py`).**
   Используется циркулярная статистика на угле $4\theta$:
   $$\theta = \frac{1}{4}\operatorname{atan2}\!\Big(\operatorname{median}(\sin 4\theta_k),\; \operatorname{median}(\cos 4\theta_k)\Big)$$
2. **Устранён разрыв фазы сетки на границе $0.0 \equiv 1.0$ (`math/lattice.py`).**
   Фаза считается циркулярно на окружности $2\pi$:
   $$\varphi = \frac{1}{2\pi}\operatorname{atan2}\!\Big(\operatorname{median}(\sin 2\pi u_k),\; \operatorname{median}(\cos 2\pi u_k)\Big)$$
3. **Убрана скрытая зависимость кластеризации от OpenCV** — ветка `cv2.connectedComponentsWithStats` заменена на чистый BFS.
4. **Удалён неиспользуемый код** (`_compute_zscore_box_f32`), а прогрев JIT-ядер Numba защищён однократным флагом `warmup_numba_kernels()`.

---

## 5. Установка для разработки и тестов (без камеры)

Рекомендуемая версия Python для работы с ускорением `numba` — **Python 3.11 / 3.12** (на Python 3.13+ пакет работает автоматически через NumPy-fallback без `numba`).

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"          # Базовая установка (OpenCV + NumPy + pytest)
# или с ускорением Numba (на Python 3.11/3.12):
pip install -e ".[fast,dev]"
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[fast,dev]"
```

---

## 6. Программное использование и режимы работы

| Режим | Метод | Что возвращает | Назначение |
| :--- | :--- | :--- | :--- |
| **Боевой (Zero-Overhead)** | `pipeline.detect_orientation(frame)` | `int` (`0..3` или `-1`) | Быстрый опрос в продакшене без сбора отладочных структур и таймингов. |
| **Диагностический** | `pipeline.detect_detailed(image)` | `DetectionReport` | Бенчмарки, визуализация, отладка, анализ `timings_ms` и `chip_votes`. |
| **Нарезка чипов (для YOLO / AOI)** | `pipeline.extract_chip_crops(image, ...)` | `List[ChipCrop]` | Выполнение только Шагов 1–3 и получение выровненных патчей каждого чипа. |

```python
from plate_vision import DetectorConfig, PlateOrientationPipeline

cfg = DetectorConfig(image_format="mono", track_roi=False)
pipeline = PlateOrientationPipeline(cfg)

corner_idx = pipeline.detect_orientation("plate_01.png")
report = pipeline.detect_detailed("plate_01.png")
crops = pipeline.extract_chip_crops(
    "plate_01.png", source="original", pad_ratio=0.30, align=True, output_size=(160, 160)
)
```

---

## 7. Запуск тестов и прогон папки с сохранёнными кадрами

### Автоматические тесты
```bash
pytest -v
```
Проверяются:
* `tests/test_lattice_math.py` — отсутствие `import cv2` в `math/` и корректность угла/сетки на поворотах `[-44.5°, -15°, 0°, 12.5°, 44.5°]`.
* `tests/test_golden_frames.py` — полный цикл на синтетических пластинах и автоматический прогон реальных снимков из `tests/fixtures/expected.json` (если папка создана).

### Прогон папки с сохранёнными изображениями (например, из `debug_frames/`)
```bash
python -c "
from pathlib import Path
import cv2
from plate_vision import DetectorConfig, PlateOrientationPipeline

src_dir = Path('debug_frames')
out_dir = Path('debug_output')
out_dir.mkdir(exist_ok=True)

pipeline = PlateOrientationPipeline(DetectorConfig(image_format='auto'))

for img_path in sorted(src_dir.glob('*.*')):
    if img_path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
        continue
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    rep = pipeline.detect_detailed(gray)
    algo_ms = rep.timings_ms.get('algo_only', 0.0)
    print(f'{img_path.name:25s} | ok={str(rep.success):5s} | key={rep.corner_code:12s} | '
          f'grid={rep.grid_shape} ({rep.detected_nodes}/{rep.total_nodes}) | '
          f'conf={rep.confidence:.2f} | {algo_ms:.1f} ms | {rep.error_msg}')
"
```

---

## 8. Расширение библиотеки (YOLO и интеграция в C++/Qt)

* **Замена Шага 4 на YOLO:** реализуйте класс с методом `analyze(full_gray, grid, scale, collect_debug) -> KeyAnalysisResult` (контракт `IKeyAnalyzer`) и передайте его в `PlateOrientationPipeline(config=..., key_analyzer=YoloKeyAnalyzer(...))`.
* **Подключение в C++/Qt-монолит (`GalvanicAutomation`):** добавьте репозиторий как Git-субмодуль в `external/rp-opencv-plate-vision`, установите `pip install -e external/rp-opencv-plate-vision` в `venv` воркера — `python_workers/vision_worker.py` автоматически подхватит `PlateOrientationPipeline`.