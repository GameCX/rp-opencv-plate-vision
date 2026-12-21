from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import math
import numpy as np

CORNER_NAMES = ("ВЕРХНИЙ ЛЕВЫЙ", "ВЕРХНИЙ ПРАВЫЙ", "НИЖНИЙ ЛЕВЫЙ", "НИЖНИЙ ПРАВЫЙ")
CORNER_CODES = ("TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT")
FOUR_PI = 4.0 * math.pi

Point2D = Tuple[float, float]
GridKey = Tuple[int, int]
BBoxXYWH = Tuple[int, int, int, int]
BlobCandidate = Tuple[float, float, float]  # (cx, cy, size)


@dataclass(frozen=True)
class DetectorConfig:
    """Конфигурация детектора ориентации пластины."""
    image_format: str = "auto"                        # "auto" | "mono" | "bgr" | "rgb"
    expected_size: Optional[Tuple[int, int]] = None   # None ("auto") или (width, height) камеры
    working_max_side: float = 1024.0
    track_roi: bool = False
    # Шаги 1-2: сегментация и фильтрация кандидатов
    min_compactness: float = 0.44
    max_compactness: float = 0.90
    max_aspect_ratio: float = 1.38
    size_tolerance: float = 0.42
    otsu_factors: Tuple[float, ...] = (0.76, 0.88, 1.00)
    # Шаг 3: построение сетки
    min_grid_rows: int = 2
    max_grid_rows: int = 12
    min_grid_cols: int = 2
    max_grid_cols: int = 30
    min_total_nodes: int = 4
    node_snap_ratio: float = 0.40
    max_grid_gap: int = 1
    line_fill_ratio: float = 0.45
    perspective_pred: bool = True
    soft_inner_probe: bool = True
    # Шаг 4: субпиксельные углы и ключи
    sample_ratio: float = 0.45
    min_sample_chips: int = 7
    ray_step: int = 3
    soft_outlier_px: float = 0.0
    corner_patch_ratio: float = 0.20
    corner_offset_ratio: float = 0.65
    global_vote_min_score: float = 1.03
    fast_mode: bool = True


@dataclass(frozen=True)
class LatticeBasis:
    """Базис ортогональной решётки чипов в координатах рабочего кадра."""
    ox: float
    oy: float
    angle_deg: float
    sh: float
    sv: float
    vhx: float
    vhy: float
    vvx: float
    vvy: float


@dataclass
class GridResult:
    """Итог Шага 3: реконструированная сетка чипов."""
    nodes: Dict[GridKey, Point2D]
    verified_keys: Set[GridKey]
    angle_deg: float
    step_h: float
    step_v: float
    grid_shape: Tuple[int, int]  # (rows, cols)
    detected_nodes: int
    med_size: float


@dataclass
class ChipDebugInfo:
    grid_i: int
    grid_j: int
    center: Point2D
    corners: List[Point2D]
    key_corner_idx: int
    key_score: float


@dataclass
class ChipCrop:
    """Вырезка отдельного чипа для передачи во внешний алгоритм (например, YOLO)."""
    grid_i: int
    grid_j: int
    center: Point2D
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) в координатах выбранного источника
    patch: np.ndarray


@dataclass
class KeyAnalysisResult:
    """Итог Шага 4: определение ориентации ключа."""
    winner_idx: int
    chip_votes: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    confidence: float = 0.0
    chips_debug: List[ChipDebugInfo] = field(default_factory=list)


@dataclass
class DetectionReport:
    """Полный диагностический отчёт (формируется в detect_detailed)."""
    success: bool
    winner_idx: int
    corner_code: str = "NONE"
    corner_name: str = "НЕ ОПРЕДЕЛЕНО"
    error_msg: str = ""
    chip_votes: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    confidence: float = 0.0
    grid_shape: Tuple[int, int] = (0, 0)
    total_nodes: int = 0
    detected_nodes: int = 0
    timings_ms: Dict[str, float] = field(default_factory=dict)
    chips: List[ChipDebugInfo] = field(default_factory=list)
    roi_box: BBoxXYWH = (0, 0, 0, 0)
    scale: float = 1.0