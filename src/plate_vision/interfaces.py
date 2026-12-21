from typing import Callable, Dict, Optional, Protocol
import numpy as np
from .types import GridKey, GridResult, KeyAnalysisResult, LatticeBasis, Point2D

# Колбэк локальной проверки наличия чипа в предсказанной точке (x, y, is_inner)
ProbeFn = Callable[[float, float, bool], Optional[Point2D]]

# Фабрика пробера: вызывается математикой после первичной кластеризации,
# когда уже известны начальные узлы (для построения медианного шаблона) и шаги сетки
ProberFactory = Callable[[Dict[GridKey, Point2D], LatticeBasis, float], ProbeFn]


class IKeyAnalyzer(Protocol):
    """Контракт Шага 4: анализ ориентации ключа (OpenCV или YOLO)."""

    def analyze(
        self,
        full_gray: np.ndarray,
        grid: GridResult,
        scale: float,
        collect_debug: bool = False,
    ) -> KeyAnalysisResult: ...