from typing import List, Tuple
import math
import numpy as np
from ..types import Point2D

Quad4 = Tuple[Point2D, Point2D, Point2D, Point2D]


def intersect_4_edges(
    l_top: List[float],
    l_bot: List[float],
    l_left: List[float],
    l_right: List[float],
) -> Quad4:
    """Находит 4 угла чипа (TL, TR, BR, BL) как пересечение параметрических прямых (vx, vy, x0, y0)."""
    vx1_0, vy1_0, x1_0, y1_0 = l_top
    vx1_1, vy1_1, x1_1, y1_1 = l_bot
    vx2_0, vy2_0, x2_0, y2_0 = l_left
    vx2_1, vy2_1, x2_1, y2_1 = l_right

    res: List[Point2D] = []
    for vx1, vy1, x1, y1, vx2, vy2, x2, y2 in (
        (vx1_0, vy1_0, x1_0, y1_0, vx2_0, vy2_0, x2_0, y2_0),
        (vx1_0, vy1_0, x1_0, y1_0, vx2_1, vy2_1, x2_1, y2_1),
        (vx1_1, vy1_1, x1_1, y1_1, vx2_1, vy2_1, x2_1, y2_1),
        (vx1_1, vy1_1, x1_1, y1_1, vx2_0, vy2_0, x2_0, y2_0),
    ):
        denom = vx1 * vy2 - vy1 * vx2
        if -1e-6 < denom < 1e-6:
            res.append((x1, y1))
        else:
            t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / denom
            res.append((x1 + t * vx1, y1 + t * vy1))
    return (res[0], res[1], res[2], res[3])


def compute_ideal_corners(
    pcx: float,
    pcy: float,
    dx_h: float,
    dy_h: float,
    dx_v: float,
    dy_v: float,
) -> Quad4:
    """Возвращает 4 идеальных угла (TL, TR, BR, BL) относительно локального центра (pcx, pcy)."""
    return (
        (pcx - dx_h - dx_v, pcy - dy_h - dy_v),
        (pcx + dx_h - dx_v, pcy + dy_h - dy_v),
        (pcx + dx_h + dx_v, pcy + dy_h + dy_v),
        (pcx - dx_h + dx_v, pcy - dy_h + dy_v),
    )


def filter_corners_by_deviation(
    cand: Quad4,
    ideal: Quad4,
    max_dev_sq: float,
) -> Quad4:
    """Откатывает угол к идеальному, если его отклонение превышает допустимый радиус."""
    out = tuple(
        c if ((c[0] - id_p[0]) ** 2 + (c[1] - id_p[1]) ** 2) <= max_dev_sq else id_p
        for c, id_p in zip(cand, ideal)
    )
    return (out[0], out[1], out[2], out[3])


def compute_aligned_crop_quad(
    cx: float,
    cy: float,
    half_side: float,
    angle_deg: float,
) -> np.ndarray:
    """Возвращает матрицу (4, 2) float32 вершин (TL, TR, BR, BL) для выровненного кропа чипа."""
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    dx_h, dy_h = half_side * cos_a, half_side * sin_a
    dx_v, dy_v = -half_side * sin_a, half_side * cos_a
    return np.array(
        [
            [cx - dx_h - dx_v, cy - dy_h - dy_v],
            [cx + dx_h - dx_v, cy + dy_h - dy_v],
            [cx + dx_h + dx_v, cy + dy_h + dy_v],
            [cx - dx_h + dx_v, cy - dy_h + dy_v],
        ],
        dtype=np.float32,
    )