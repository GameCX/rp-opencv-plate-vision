# `plate_vision` — Модульный детектор ориентации и нарезки чипов на пластинах

Библиотека предназначена для высокоскоростного определения ориентации (положения ключа: `0` — `TOP_LEFT`, `1` — `TOP_RIGHT`, `2` — `BOTTOM_LEFT`, `3` — `BOTTOM_RIGHT`) и извлечения выровненных вырезок чипов на медных пластинах с матрицей тёмных чипов произвольного размера (от $2 \times 2$ до $12 \times 30$).

Алгоритм устойчив к перспективным искажениям при съёмке под углом, неравномерному освещению, бликам на меди и пропущенным/засвеченным чипам. Пакет спроектирован так, чтобы работать как самостоятельно на Python, так и в роли субмодуля/воркера в составе более крупной системы (например, C++/Qt-монолита автоматизации линии).

---

## 1. Архитектура и структура кода

Код разделён на два независимых слоя — **чистую математику (`math/`)** без зависимости от OpenCV и **пиксельную обработку (`cv/`)**, объединённые единым фасадом **`PlateOrientationPipeline`**:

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
└── tests/
    ├── test_lattice_math.py # Unit-тесты геометрии/сетки + тест-охранник на отсутствие cv2 в math/
    └── test_golden_frames.py# Регрессионные тесты на синтетических и реальных кадрах
```

**Ключевые архитектурные принципы:**
* **Изоляция математики:** слой `math/` не импортирует `cv2` (это контролируется автоматическим тестом `test_math_layer_has_no_cv2_imports`), что позволяет тестировать геометрию на синтетических точках и при необходимости 1-в-1 перенести её на C++.
* **Инверсия зависимостей в Шаге 3:** `math/lattice.py` управляет расширением сетки, вызывая локальную проверку картинки через колбэк `ProbeFn`.
* **Сменный Шаг 4 (`IKeyAnalyzer`):** анализ ключа отделён интерфейсом — классический `OpenCvKeyAnalyzer` можно заменить на нейросеть (например, `YOLO11n-cls` / `YOLO11n`) без изменения Шагов 1–3.

---

## 2. Как работают алгоритмы (пайплайн Шагов 0–4)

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

## 3. Какие алгоритмические проблемы исправлены при рефакторинге

1. **Устранён разрыв угла решётки около $\pm 45^\circ$ (`math/lattice.py`).**
   Ранее угол считался линейной медианой по диапазону $[-45^\circ, 45^\circ]$: если пластина лежала под $\approx 45^\circ$, половина векторов давала $+44^\circ$, половина $-45^\circ$, и медиана «прыгала» в $0^\circ$. Теперь используется циркулярная статистика на угле $4\theta$:
   $$\theta = \frac{1}{4}\operatorname{atan2}\!\Big(\operatorname{median}(\sin 4\theta_k),\; \operatorname{median}(\cos 4\theta_k)\Big)$$
2. **Устранён разрыв фазы сетки на границе $0.0 \equiv 1.0$ (`math/lattice.py`).**
   Ранее `np.median(uv % 1.0)` при идеальном выравнивании (например, $\theta = 0^\circ$) усреднял значения около `0.0` и `0.999999`, давая ложный сдвиг фазы `0.5` и разрушая сетку. Теперь фаза считается циркулярно на окружности $2\pi$:
   $$\varphi = \frac{1}{2\pi}\operatorname{atan2}\!\Big(\operatorname{median}(\sin 2\pi u_k),\; \operatorname{median}(\cos 2\pi u_k)\Big)$$
3. **Убрана скрытая зависимость кластеризации от OpenCV.**
   Ветка `cv2.connectedComponentsWithStats` заменена на единый чистый BFS в `extract_largest_cluster`, что сделало `math/lattice.py` полностью независимым от `cv2`.
4. **Удалён неиспользуемый код** (например, `_compute_zscore_box_f32`), а прогрев JIT-ядер Numba защищён однократным флагом `warmup_numba_kernels()`.

---

## 4. Установка окружения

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

## 5. Использование и режимы работы

| Режим | Метод | Что возвращает | Назначение |
| :--- | :--- | :--- | :--- |
| **Боевой (Zero-Overhead)** | `pipeline.detect_orientation(frame)` | `int` (`0..3` или `-1`) | Быстрый опрос в продакшене без сбора отладочных структур и таймингов. |
| **Диагностический** | `pipeline.detect_detailed(image)` | `DetectionReport` | Бенчмарки, визуализация, отладка, анализ `timings_ms` и `chip_votes`. |
| **Нарезка чипов (для YOLO / AOI)** | `pipeline.extract_chip_crops(image, ...)` | `List[ChipCrop]` | Выполнение только Шагов 1–3 и получение выровненных патчей каждого чипа. |

### Базовый пример на Python
```python
from plate_vision import DetectorConfig, PlateOrientationPipeline

cfg = DetectorConfig(image_format="mono", track_roi=False)
pipeline = PlateOrientationPipeline(cfg)

# 1. Боевой режим (принимает путь к файлу или np.ndarray)
corner_idx = pipeline.detect_orientation("plate_01.png")

# 2. Диагностический режим
report = pipeline.detect_detailed("plate_01.png")
print(report.success, report.corner_code, report.grid_shape, report.timings_ms)

# 3. Вырезки выровненных чипов 160x160 для подачи в YOLO
crops = pipeline.extract_chip_crops(
    "plate_01.png",
    source="original",
    pad_ratio=0.30,
    align=True,
    output_size=(160, 160),
)
```

---

## 6. Запуск тестов и прогон на реальных изображениях

### Запуск автоматических тестов
Из корня репозитория (с активированным `.venv`):
```bash
pytest -v
```
Проверяются:
* `tests/test_lattice_math.py` — отсутствие `import cv2` в `math/` и корректность угла/сетки на поворотах `[-44.5°, -15°, 0°, 12.5°, 44.5°]`.
* `tests/test_golden_frames.py` — совпадение результатов на синтетической пластине.

### Прогон на одном реальном изображении или папке со снимками
Вы можете прогнать папку с реальными кадрами с камер (`VisCam` / `JOVETEK`) одной командой из терминала (или сохранить этот код как `tools/run_folder.py`):

```bash
python -c "
from pathlib import Path
import cv2
from plate_vision import DetectorConfig, PlateOrientationPipeline

src_dir = Path('path/to/your/images')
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

    # Сохраняем визуализацию с ROI, центрами чипов и найденными ключами
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for chip in rep.chips:
        cv2.circle(vis, (int(chip.center[0]), int(chip.center[1])), 4, (0, 255, 0), -1)
        if chip.key_corner_idx >= 0 and len(chip.corners) == 4:
            idx = (0, 1, 3, 2)[chip.key_corner_idx]
            kx, ky = int(chip.corners[idx][0]), int(chip.corners[idx][1])
            cv2.circle(vis, (kx, ky), 6, (0, 0, 255), -1)
    cv2.imwrite(str(out_dir / f'{img_path.stem}_vis.png'), vis)
"
```

---

## 7. Как расширять библиотеку (подключение YOLO и других модулей)

### Замена Шага 4 на YOLO (через `IKeyAnalyzer`)
Создайте новый класс (например, `src/plate_vision/cv/yolo_key_analyzer.py`), реализующий метод `analyze(full_gray, grid, scale, collect_debug) -> KeyAnalysisResult`:

```python
from plate_vision import DetectorConfig, PlateOrientationPipeline
from plate_vision.cv.cropper import extract_crops_from_grid
from plate_vision.types import GridResult, KeyAnalysisResult
import numpy as np

class YoloKeyAnalyzer:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path  # Загрузка ONNX / Ultralytics модели

    def analyze(
        self,
        full_gray: np.ndarray,
        grid: GridResult,
        scale: float,
        collect_debug: bool = False,
    ) -> KeyAnalysisResult:
        # 1. Нарезать выровненные чипы по grid
        # 2. Прогнать батч через YOLO11n-cls / YOLO11n
        # 3. Вернуть KeyAnalysisResult(winner_idx=..., chip_votes=..., confidence=...)
        ...

pipeline = PlateOrientationPipeline(
    config=DetectorConfig(image_format="mono"),
    key_analyzer=YoloKeyAnalyzer("models/yolo11n_cls.onnx"),
)
```

### Подключение в C++/Qt-проект как Git-субмодуль
1. Добавьте репозиторий в `external/plate_vision` основного проекта (`git submodule add <url> external/plate_vision`).
2. Установите пакет в `venv` воркера: `pip install -e external/plate_vision`.
3. В `python_workers/vision_worker.py` импортируйте `PlateOrientationPipeline` и вызывайте `detect_detailed(frame)` или `extract_chip_crops(frame)` по запросу от C++-адаптера.