from dataclasses import dataclass, field
from collections import deque
from typing import List, Tuple, Optional, Dict, Any, Union
import math
import time
import cv2
import numpy as np

CORNER_NAMES = ("ВЕРХНИЙ ЛЕВЫЙ", "ВЕРХНИЙ ПРАВЫЙ", "НИЖНИЙ ЛЕВЫЙ", "НИЖНИЙ ПРАВЫЙ")
CORNER_CODES = ("TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT")
FOUR_PI = 4.0 * math.pi


@dataclass(frozen=True)
class DetectorConfig:
    """Конфигурация детектора (по умолчанию настроена на победителя 04_Persp_InnerProbe45)."""
    # Входные параметры изображения
    image_format: str = "auto"                    # "auto" | "mono" | "bgr" | "rgb"
    expected_size: Optional[Tuple[int, int]] = None  # None ("auto") или (width, height) для предрасчёта масштаба
    working_max_side: float = 1024.0

    # Пороги сегментации и фильтрации кандидатов (Step 1-2)
    min_compactness: float = 0.44
    max_compactness: float = 0.90
    max_aspect_ratio: float = 1.38
    size_tolerance: float = 0.42
    otsu_factors: Tuple[float, ...] = (0.76, 0.88, 1.00)

    # Параметры построения сетки (Step 3)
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

    # Параметры уточнения углов и ключей (Step 4)
    sample_ratio: float = 0.45
    min_sample_chips: int = 7
    ray_step: int = 3
    soft_outlier_px: float = 0.0
    corner_patch_ratio: float = 0.20
    corner_offset_ratio: float = 0.65
    global_vote_min_score: float = 1.03

    # Режим работы (производительность vs диагностика)
    fast_mode: bool = True                        # True: минимум аллокаций для реалтайма; False: полный отчёт


@dataclass
class ChipDebugInfo:
    grid_i: int
    grid_j: int
    center: Tuple[float, float]
    corners: List[Tuple[float, float]]
    key_corner_idx: int
    key_score: float


@dataclass
class DetectionReport:
    """Полный отчёт (формируется только при fast_mode=False или вызове detect_detailed)."""
    success: bool
    winner_idx: int                               # 0..3 или -1 при ошибке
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
    roi_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    scale: float = 1.0


class PlateOrientationDetector:
    """
    Высокоскоростной детектор ориентации медных пластин с чипами.
    Поддерживает реалтайм работу с монокамерой (zero-overhead) и отладочный режим.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.cfg = config or DetectorConfig()
        self._k3 = np.ones((3, 3), np.uint8)

        # Предрасчёт геометрии для фиксированного разрешения камеры (если задано)
        self._fixed_scale: Optional[float] = None
        self._fixed_small_wh: Optional[Tuple[int, int]] = None
        if self.cfg.expected_size is not None:
            ew, eh = self.cfg.expected_size
            sc = self.cfg.working_max_side / float(max(ew, eh))
            self._fixed_scale = sc
            self._fixed_small_wh = (max(16, int(round(ew * sc))), max(16, int(round(eh * sc))))

    # -------------------------------------------------------------------------
    # Публичный API
    # -------------------------------------------------------------------------

    def detect_orientation(self, image: Union[np.ndarray, str]) -> int:
        """
        Боевой метод для реалтайма (например, с монокамеры).
        Возвращает индекс угла (0..3) или -1, если пластина/ключи не распознаны.
        Не собирает отладочные структуры и тайминги.
        """
        full_gray = self._prepare_gray(image)
        if full_gray is None:
            return -1

        small_gray, scale = self._resize_working(full_gray)
        roi_box = self._step1_segment_plate_roi(small_gray)
        rx, ry, rw, rh = roi_box

        blobs, med_size, norm_roi = self._step2_extract_candidates(small_gray[ry:ry + rh, rx:rx + rw], (rx, ry))
        if len(blobs) < self.cfg.min_total_nodes:
            return -1

        grid_res = self._step3_build_grid(blobs, med_size, small_gray, norm_roi, roi_box, raise_on_err=False)
        if grid_res is None:
            return -1
        nodes, verified_keys, ang, sh, sv, _, _ = grid_res

        winner_idx, _, _, _ = self._step4_refine_corners_and_keys(
            full_gray, nodes, verified_keys, scale, ang, sh, sv, med_size, collect_debug=False
        )
        return winner_idx

    def detect_detailed(self, image: Union[np.ndarray, str]) -> DetectionReport:
        """
        Диагностический метод для тестирования, бенчмарков и отрисовки оверлеев.
        Возвращает полный DetectionReport с таймингами, сеткой и голосами чипов.
        """
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        full_gray = self._prepare_gray(image)
        if full_gray is None:
            return DetectionReport(success=False, winner_idx=-1, error_msg="Некорректное изображение или файл не найден")
        small_gray, scale = self._resize_working(full_gray)
        timings["1_load_resize"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        roi_box = self._step1_segment_plate_roi(small_gray)
        rx, ry, rw, rh = roi_box
        blobs, med_size, norm_roi = self._step2_extract_candidates(small_gray[ry:ry + rh, rx:rx + rw], (rx, ry))
        timings["2_roi_and_blobs"] = (time.perf_counter() - t0) * 1000.0

        if len(blobs) < self.cfg.min_total_nodes:
            timings["total"] = (time.perf_counter() - t_start) * 1000.0
            timings["algo_only"] = timings["total"] - timings["1_load_resize"]
            return DetectionReport(
                success=False, winner_idx=-1, error_msg="Мало кандидатов",
                timings_ms=timings, roi_box=roi_box, scale=scale
            )

        t0 = time.perf_counter()
        try:
            nodes, verified_keys, ang, sh, sv, grid_shape, det_cnt = self._step3_build_grid(
                blobs, med_size, small_gray, norm_roi, roi_box, raise_on_err=True
            )
        except ValueError as exc:
            timings["3_build_grid"] = (time.perf_counter() - t0) * 1000.0
            timings["total"] = (time.perf_counter() - t_start) * 1000.0
            timings["algo_only"] = timings["total"] - timings["1_load_resize"]
            return DetectionReport(
                success=False, winner_idx=-1, error_msg=str(exc),
                timings_ms=timings, roi_box=roi_box, scale=scale
            )
        timings["3_build_grid"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        winner_idx, chip_votes, confidence, chips_debug = self._step4_refine_corners_and_keys(
            full_gray, nodes, verified_keys, scale, ang, sh, sv, med_size, collect_debug=True
        )
        timings["4_corners_and_keys"] = (time.perf_counter() - t0) * 1000.0
        timings["total"] = (time.perf_counter() - t_start) * 1000.0
        timings["algo_only"] = timings["total"] - timings["1_load_resize"]

        success = (len(nodes) >= self.cfg.min_total_nodes) and (winner_idx >= 0)
        return DetectionReport(
            success=success,
            winner_idx=winner_idx,
            corner_code=CORNER_CODES[winner_idx] if winner_idx >= 0 else "NONE",
            corner_name=CORNER_NAMES[winner_idx] if winner_idx >= 0 else "НЕ ОПРЕДЕЛЕНО",
            error_msg="" if success else "Не распознаны ключи",
            chip_votes=chip_votes,
            confidence=confidence,
            grid_shape=grid_shape,
            total_nodes=len(nodes),
            detected_nodes=det_cnt,
            timings_ms=timings,
            chips=chips_debug,
            roi_box=roi_box,
            scale=scale,
        )

    # -------------------------------------------------------------------------
    # Внутренняя подготовка кадра
    # -------------------------------------------------------------------------

    def _prepare_gray(self, image: Union[np.ndarray, str]) -> Optional[np.ndarray]:
        if isinstance(image, str):
            return cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if not isinstance(image, np.ndarray) or image.size == 0:
            return None

        fmt = self.cfg.image_format
        if fmt == "mono" or (fmt == "auto" and image.ndim == 2):
            return image if image.ndim == 2 else image[:, :, 0]
        if image.ndim == 3:
            if image.shape[2] == 1:
                return image[:, :, 0]
            if fmt == "rgb":
                return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def _resize_working(self, full_gray: np.ndarray) -> Tuple[np.ndarray, float]:
        if self._fixed_scale is not None and self._fixed_small_wh is not None:
            h, w = full_gray.shape
            if (w, h) == self.cfg.expected_size:
                return cv2.resize(full_gray, self._fixed_small_wh, interpolation=cv2.INTER_AREA), self._fixed_scale

        scale = self.cfg.working_max_side / float(max(full_gray.shape))
        small_gray = cv2.resize(full_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return small_gray, scale

    # -------------------------------------------------------------------------
    # Шаг 1: Сегментация ROI пластины
    # -------------------------------------------------------------------------

    def _step1_segment_plate_roi(self, gray_small: np.ndarray) -> Tuple[int, int, int, int]:
        h, w = gray_small.shape
        ds = 4
        hs, ws = max(16, h // ds), max(16, w // ds)
        tiny = cv2.resize(gray_small, (ws, hs), interpolation=cv2.INTER_AREA)

        grad = cv2.morphologyEx(tiny, cv2.MORPH_GRADIENT, self._k3)
        blur_k = max(5, int(min(hs, ws) * 0.055) | 1)
        density = cv2.boxFilter(grad, -1, (blur_k, blur_k), normalize=True)

        otsu_t, _ = cv2.threshold(density, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, mask = cv2.threshold(density, otsu_t * 0.55, 255, cv2.THRESH_BINARY)
        close_k = max(5, int(min(hs, ws) * 0.04) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k)))

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return (0, 0, w, h)

        x, y, bw, bh = [v * ds for v in cv2.boundingRect(max(cnts, key=cv2.contourArea))]
        px, py = int(bw * 0.04), int(bh * 0.04)
        x1, y1, x2, y2 = max(0, x - px), max(0, y - py), min(w, x + bw + px), min(h, y + bh + py)
        return (x1, y1, x2 - x1, y2 - y1) if (x2 - x1) >= 30 and (y2 - y1) >= 30 else (0, 0, w, h)

    # -------------------------------------------------------------------------
    # Шаг 2: Поиск кандидатов-чипов
    # -------------------------------------------------------------------------

    @staticmethod
    def _compute_zscore_box(gf: np.ndarray, gf_sq: np.ndarray, k: int) -> np.ndarray:
        k_odd = max(7, int(k) | 1)
        mean = cv2.boxFilter(gf, -1, (k_odd, k_odd), normalize=True)
        sq_mean = cv2.boxFilter(gf_sq, -1, (k_odd, k_odd), normalize=True)
        std = np.sqrt(np.maximum(0.0, sq_mean - mean * mean)) + 12.0
        return np.clip(((gf - mean) / std) * 45.0 + 140.0, 0, 255).astype(np.uint8)

    def _build_norm_roi(self, gray_roi: np.ndarray) -> np.ndarray:
        gf = gray_roi.astype(np.float32)
        gf_sq = gf * gf
        h, w = gray_roi.shape
        s_base = max(15, int(min(h, w) * 0.14) | 1)
        zs = [self._compute_zscore_box(gf, gf_sq, sc) for sc in (max(11, int(s_base * 0.60)), s_base, int(s_base * 1.75))]
        return cv2.GaussianBlur(cv2.min(cv2.min(zs[0], zs[1]), zs[2]), (5, 5), 0)

    def _collect_blobs(self, th: np.ndarray, min_area: float, max_area: float, ox: int, oy: int) -> List[Tuple[float, float, float]]:
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs: List[Tuple[float, float, float]] = []
        min_c, max_c, max_ar = self.cfg.min_compactness, self.cfg.max_compactness, self.cfg.max_aspect_ratio

        for c in cnts:
            if len(c) < 5:
                continue
            area = cv2.contourArea(c)
            if not (min_area < area < max_area):
                continue
            perim = cv2.arcLength(c, True)
            if perim <= 0.0 or not (min_c < (FOUR_PI * area) / (perim * perim) < max_c):
                continue
            rw, rh = cv2.minAreaRect(c)[1]
            if rw < 1.0 or rh < 1.0 or ((rw / rh) if rw >= rh else (rh / rw)) > max_ar:
                continue
            M = cv2.moments(c)
            m00 = M["m00"]
            if m00 > 0.0:
                inv = 1.0 / m00
                blobs.append((ox + M["m10"] * inv, oy + M["m01"] * inv, math.sqrt(area)))
        return blobs

    def _step2_extract_candidates(self, gray_roi: np.ndarray, offset_xy: Tuple[int, int]) -> Tuple[List[Tuple[float, float, float]], float, np.ndarray]:
        h, w = gray_roi.shape
        ox, oy = offset_xy
        short_side = float(min(h, w))
        min_s, max_s = max(5.0, short_side / 24.0), max(18.0, short_side / 1.6)
        min_area, max_area = min_s * min_s, max_s * max_s

        norm_roi = self._build_norm_roi(gray_roi)
        otsu_val, _ = cv2.threshold(norm_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        best_uniform: List[Tuple[float, float, float]] = []
        best_med = (min_s + max_s) * 0.35
        tol = self.cfg.size_tolerance

        for factor in self.cfg.otsu_factors:
            _, th = cv2.threshold(norm_roi, otsu_val * factor, 255, cv2.THRESH_BINARY_INV)
            blobs = self._collect_blobs(th, min_area, max_area, ox, oy)
            if len(blobs) < 4:
                continue
            med_s = float(np.median([b[2] for b in blobs]))
            lo_s, hi_s = (1.0 - tol) * med_s, (1.0 + tol) * med_s
            uniform = [b for b in blobs if lo_s < b[2] < hi_s]
            if len(uniform) > len(best_uniform):
                best_uniform, best_med = uniform, med_s

        return best_uniform, best_med, norm_roi

    # -------------------------------------------------------------------------
    # Шаг 3: Построение и реконструкция сетки чипов
    # -------------------------------------------------------------------------

    def _extract_largest_cluster(self, raw_nodes: dict, O: np.ndarray, sh: float, sv: float, vh: np.ndarray, vv: np.ndarray) -> dict:
        max_d2 = (min(sh, sv) * self.cfg.node_snap_ratio) ** 2
        valid = {
            ij: pt for ij, pt in raw_nodes.items()
            if (pt[0] - (O[0] + ij[0] * sh * vh[0] + ij[1] * sv * vv[0])) ** 2 +
               (pt[1] - (O[1] + ij[0] * sh * vh[1] + ij[1] * sv * vv[1])) ** 2 <= max_d2
        }
        if not valid:
            return {}

        step = self.cfg.max_grid_gap + 1
        offsets = [(di, dj) for di in range(-step, step + 1) for dj in range(-step, step + 1) if di or dj]
        unvisited, best_cluster = set(valid.keys()), set()

        while unvisited:
            start = next(iter(unvisited))
            cluster = {start}
            q = deque([start])
            unvisited.remove(start)
            while q:
                ci, cj = q.popleft()
                for di, dj in offsets:
                    nb = (ci + di, cj + dj)
                    if nb in unvisited:
                        unvisited.remove(nb)
                        cluster.add(nb)
                        q.append(nb)
            if len(cluster) > len(best_cluster):
                best_cluster = cluster

        return {k: valid[k] for k in best_cluster}

    @staticmethod
    def _build_median_chip_template(
        small_gray: np.ndarray, norm_roi: np.ndarray, roi_box: Tuple[int, int, int, int],
        nodes: dict, med_size: float
    ) -> Optional[np.ndarray]:
        r = max(5, int(round(med_size * 0.65)))
        rx, ry, rw, rh = roi_box
        h, w = small_gray.shape
        n_tmpl = min(14, max(3, int(round(len(nodes) * 0.40))))
        crops = []
        for (px, py) in list(nodes.values())[:n_tmpl]:
            ix, iy = int(round(px)), int(round(py))
            if ix - r < 0 or iy - r < 0 or ix + r + 1 > w or iy + r + 1 > h:
                continue
            if ix - r >= rx and iy - r >= ry and ix + r + 1 <= rx + rw and iy + r + 1 <= ry + rh:
                crops.append(norm_roi[iy - ry - r:iy - ry + r + 1, ix - rx - r:ix - rx + r + 1])
            else:
                crops.append(small_gray[iy - r:iy + r + 1, ix - r:ix + r + 1])
        return np.median(np.stack(crops, axis=0), axis=0).astype(np.uint8) if len(crops) >= 3 else None

    def _probe_local_chip(
        self, small_gray: np.ndarray, norm_roi: np.ndarray, roi_box: Tuple[int, int, int, int],
        px: int, py: int, r: int, min_a: float, max_a: float, max_r: float,
        chip_tmpl: Optional[np.ndarray] = None, is_inner: bool = False
    ) -> Optional[Tuple[float, float]]:
        h, w = small_gray.shape
        rx, ry, rw, rh = roi_box
        x1, y1, x2, y2 = max(0, px - r), max(0, py - r), min(w, px + r), min(h, py + r)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return None

        roi = norm_roi[y1 - ry:y2 - ry, x1 - rx:x2 - rx] if (x1 >= rx and y1 >= ry and x2 <= rx + rw and y2 <= ry + rh) else small_gray[y1:y2, x1:x2]

        soft = is_inner and self.cfg.soft_inner_probe
        if (int(roi.max()) - int(roi.min())) < (16 if soft else 22):
            return None

        otsu_loc, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, lt = cv2.threshold(roi, otsu_loc * 0.88, 255, cv2.THRESH_BINARY_INV)

        comp_thr = 0.35 if soft else 0.45
        lc, _ = cv2.findContours(lt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in lc:
            if len(c) < 5:
                continue
            a = cv2.contourArea(c)
            if not (min_a < a < max_a):
                continue
            per = cv2.arcLength(c, True)
            if per > 0.0 and (FOUR_PI * a) / (per * per) > comp_thr:
                M = cv2.moments(c)
                if M["m00"] > 0.0:
                    cx, cy = x1 + M["m10"] / M["m00"], y1 + M["m01"] / M["m00"]
                    if math.hypot(cx - px, cy - py) < max_r:
                        return (cx, cy)

        if chip_tmpl is not None and roi.shape[0] >= chip_tmpl.shape[0] and roi.shape[1] >= chip_tmpl.shape[1]:
            _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(roi, chip_tmpl, cv2.TM_CCOEFF_NORMED))
            if max_val > (0.48 if soft else 0.62):
                cx = float(x1 + max_loc[0] + chip_tmpl.shape[1] * 0.5)
                cy = float(y1 + max_loc[1] + chip_tmpl.shape[0] * 0.5)
                if math.hypot(cx - px, cy - py) < max_r:
                    return (cx, cy)
        return None

    def _predict_nb(self, i: int, j: int, nodes: dict, O: np.ndarray, sh: float, sv: float, vh: np.ndarray, vv: np.ndarray) -> Tuple[float, float]:
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb1 = (i + di, j + dj)
            if nb1 in nodes:
                if self.cfg.perspective_pred and (nb2 := (i + 2 * di, j + 2 * dj)) in nodes:
                    x1, y1 = nodes[nb1]
                    x2, y2 = nodes[nb2]
                    return (2.0 * x1 - x2, 2.0 * y1 - y2)
                nx, ny = nodes[nb1]
                return (nx - di * sh * vh[0] - dj * sv * vv[0], ny - di * sh * vh[1] - dj * sv * vv[1])
        return (float(O[0] + i * sh * vh[0] + j * sv * vv[0]), float(O[1] + i * sh * vh[1] + j * sv * vv[1]))

    def _step3_build_grid(
        self, blobs: List[Tuple[float, float, float]], med_size: float,
        small_gray: np.ndarray, norm_roi: np.ndarray, roi_box: Tuple[int, int, int, int],
        raise_on_err: bool = False
    ):
        P = np.array([[b[0], b[1]] for b in blobs], dtype=np.float64)
        diff = P[None, :, :] - P[:, None, :]
        d2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        np.fill_diagonal(d2, np.inf)
        deltas = P[np.argmin(d2, axis=1)] - P
        ang = float(np.median(((np.degrees(np.arctan2(deltas[:, 1], deltas[:, 0])) + 45.0) % 90.0) - 45.0))

        rad = math.radians(ang)
        vh = np.array([math.cos(rad), math.sin(rad)])
        vv = np.array([-vh[1], vh[0]])

        ph, pv = diff @ vh, diff @ vv
        min_h = np.min(np.where((ph > 0.0) & (np.abs(pv) < 0.25 * ph), ph, np.inf), axis=1)
        min_v = np.min(np.where((pv > 0.0) & (np.abs(ph) < 0.25 * pv), pv, np.inf), axis=1)
        hs, vs = min_h[np.isfinite(min_h)], min_v[np.isfinite(min_v)]

        sh = float(np.median(hs)) if hs.size > 0 else med_size * 1.8
        sv = float(np.median(vs)) if vs.size > 0 else med_size * 1.8

        uv = np.column_stack([P @ vh / sh, P @ vv / sv])
        ij = np.round(uv - np.median(uv % 1.0, axis=0)).astype(int)
        O = np.median(P - ij @ np.array([sh * vh, sv * vv]), axis=0)

        raw_nodes = {(int(c[0]), int(c[1])): (float(p[0]), float(p[1])) for c, p in zip(ij, P)}
        nodes = self._extract_largest_cluster(raw_nodes, O, sh, sv, vh, vv)
        if len(nodes) < self.cfg.min_total_nodes:
            if raise_on_err:
                raise ValueError("Не удалось выделить связный кластер сетки")
            return None

        keys_arr = np.array(list(nodes.keys()))
        min_i, max_i = int(keys_arr[:, 0].min()), int(keys_arr[:, 0].max())
        min_j, max_j = int(keys_arr[:, 1].min()), int(keys_arr[:, 1].max())
        r_probe = int(min(sh, sv) * 0.46)
        min_a, max_a, max_r = (0.55 * med_size) ** 2, (1.42 * med_size) ** 2, r_probe * 0.60
        verified_keys = set(nodes.keys())

        init_cap = (max_i - min_i + 1) * (max_j - min_j + 1)
        need_tmpl = (len(nodes) < init_cap * 0.90) or self.cfg.soft_inner_probe
        chip_tmpl = self._build_median_chip_template(small_gray, norm_roi, roi_box, nodes, med_size) if need_tmpl else None

        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                if (i, j) not in nodes:
                    px, py = self._predict_nb(i, j, nodes, O, sh, sv, vh, vv)
                    if (pt := self._probe_local_chip(small_gray, norm_roi, roi_box, int(px), int(py), r_probe, min_a, max_a, max_r, chip_tmpl, True)) is not None:
                        nodes[(i, j)] = pt
                        verified_keys.add((i, j))

        max_cols = self.cfg.max_grid_cols
        fill_ratio = self.cfg.line_fill_ratio
        for _ in range(max_cols):
            expanded = False
            if max(max_i - min_i + 1, max_j - min_j + 1) >= max_cols:
                break

            req_j = max(2, int(math.ceil((max_j - min_j + 1) * fill_ratio)))
            for cand_i, is_plus in ((max_i + 1, True), (min_i - 1, False)):
                if (max_i - min_i + 2) > max_cols:
                    continue
                found = {}
                for j in range(min_j, max_j + 1):
                    px, py = self._predict_nb(cand_i, j, nodes, O, sh, sv, vh, vv)
                    if (pt := self._probe_local_chip(small_gray, norm_roi, roi_box, int(px), int(py), r_probe, min_a, max_a, max_r, chip_tmpl, False)) is not None:
                        found[(cand_i, j)] = pt
                if len(found) >= req_j:
                    nodes.update(found)
                    verified_keys.update(found.keys())
                    max_i, min_i = (cand_i, min_i) if is_plus else (max_i, cand_i)
                    expanded = True

            req_i = max(2, int(math.ceil((max_i - min_i + 1) * fill_ratio)))
            for cand_j, is_plus in ((max_j + 1, True), (min_j - 1, False)):
                if (max_j - min_j + 2) > max_cols:
                    continue
                found = {}
                for i in range(min_i, max_i + 1):
                    px, py = self._predict_nb(i, cand_j, nodes, O, sh, sv, vh, vv)
                    if (pt := self._probe_local_chip(small_gray, norm_roi, roi_box, int(px), int(py), r_probe, min_a, max_a, max_r, chip_tmpl, False)) is not None:
                        found[(i, cand_j)] = pt
                if len(found) >= req_i:
                    nodes.update(found)
                    verified_keys.update(found.keys())
                    max_j, min_j = (cand_j, min_j) if is_plus else (max_j, cand_j)
                    expanded = True

            if not expanded:
                break

        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                if (i, j) not in nodes:
                    px, py = self._predict_nb(i, j, nodes, O, sh, sv, vh, vv)
                    if (pt := self._probe_local_chip(small_gray, norm_roi, roi_box, int(px), int(py), r_probe, min_a, max_a, max_r, chip_tmpl, True)) is not None:
                        nodes[(i, j)] = pt
                        verified_keys.add((i, j))
                    else:
                        nodes[(i, j)] = (px, py)

        rows, cols = (max_j - min_j + 1), (max_i - min_i + 1)
        if not (self.cfg.min_grid_rows <= min(rows, cols) <= self.cfg.max_grid_rows and
                self.cfg.min_grid_cols <= max(rows, cols) <= self.cfg.max_grid_cols):
            if raise_on_err:
                raise ValueError(f"Сетка {rows}x{cols} вне допустимого диапазона")
            return None

        return nodes, verified_keys, ang, sh, sv, (rows, cols), len(verified_keys)

    # -------------------------------------------------------------------------
    # Шаг 4: Субпиксельные углы и распознавание ключей
    # -------------------------------------------------------------------------

    @staticmethod
    def _intersect_lines(l1: np.ndarray, l2: np.ndarray) -> Tuple[float, float]:
        vx1, vy1, x1, y1 = float(l1[0]), float(l1[1]), float(l1[2]), float(l1[3])
        vx2, vy2, x2, y2 = float(l2[0]), float(l2[1]), float(l2[2]), float(l2[3])
        denom = vx1 * vy2 - vy1 * vx2
        if abs(denom) < 1e-6:
            return (x1, y1)
        t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / denom
        return (x1 + t * vx1, y1 + t * vy1)

    def _find_first_outward_edge(
        self, patch_f: np.ndarray, pcx: float, pcy: float,
        u_out: np.ndarray, u_tan: np.ndarray,
        s_vals: np.ndarray, r_vals: np.ndarray, r_start: int
    ) -> Optional[np.ndarray]:
        h, w = patch_f.shape
        base_x = pcx + s_vals[:, None] * u_tan[0]
        base_y = pcy + s_vals[:, None] * u_tan[1]
        xs = np.rint(base_x + r_vals[None, :] * u_out[0]).astype(np.int32)
        ys = np.rint(base_y + r_vals[None, :] * u_out[1]).astype(np.int32)

        ray_ok = (xs >= 0).all(axis=1) & (xs < w).all(axis=1) & (ys >= 0).all(axis=1) & (ys < h).all(axis=1)
        if np.count_nonzero(ray_ok) < 4:
            return None

        xs, ys = xs[ray_ok], ys[ray_ok]
        bx, by = base_x[ray_ok, 0], base_y[ray_ok, 0]

        profs = patch_f[ys, xs]
        grads = np.diff(profs, axis=1)
        dark_val = float(patch_f[int(round(pcy)), int(round(pcx))])
        cond = (grads > np.maximum(8.0, np.max(grads, axis=1, keepdims=True) * 0.45)) & (profs[:, 1:] > (dark_val + 18.0))
        has_peak = np.any(cond, axis=1)
        if np.count_nonzero(has_peak) < 4:
            return None

        first_idx = np.argmax(cond[has_peak], axis=1)
        g_val = grads[has_peak]
        bx_v, by_v = bx[has_peak], by[has_peak]

        sub = np.zeros(first_idx.size, dtype=np.float32)
        mid = (first_idx > 0) & (first_idx < g_val.shape[1] - 1)
        if np.any(mid):
            rm, im = np.nonzero(mid)[0], first_idx[mid]
            gm1, g0, gp1 = g_val[rm, im - 1], g_val[rm, im], g_val[rm, im + 1]
            denom = 2.0 * (gm1 - 2.0 * g0 + gp1)
            safe = np.abs(denom) > 1e-4
            sub_m = np.zeros_like(denom)
            sub_m[safe] = np.clip((gm1[safe] - gp1[safe]) / denom[safe], -0.5, 0.5)
            sub[mid] = sub_m

        r_hits = r_start + first_idx.astype(np.float32) + 0.5 + sub

        if self.cfg.soft_outlier_px > 0.0:
            med_r = float(np.median(r_hits))
            inliers = np.abs(r_hits - med_r) <= self.cfg.soft_outlier_px
            if np.count_nonzero(inliers) >= 4:
                r_hits, bx_v, by_v = r_hits[inliers], bx_v[inliers], by_v[inliers]

        pts = np.column_stack([bx_v + r_hits * u_out[0], by_v + r_hits * u_out[1]]).astype(np.float32)
        return cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()

    @staticmethod
    def _extract_oriented_corner_patches(
        p_norm: np.ndarray, local_corners: List[Tuple[float, float]],
        pcx: float, pcy: float, pr: int, offset_dist: float
    ) -> Optional[np.ndarray]:
        ph, pw = p_norm.shape
        d = 2 * pr
        stack = np.empty((4, d, d), dtype=np.float32)
        for idx_k, (px, py) in enumerate((local_corners[0], local_corners[1], local_corners[3], local_corners[2])):
            vx, vy = px - pcx, py - pcy
            nrm = math.hypot(vx, vy)
            if nrm < 1e-3:
                return None
            s_dir = offset_dist / nrm
            zx, zy = int(round(px + vx * s_dir)), int(round(py + vy * s_dir))
            if zx - pr < 0 or zy - pr < 0 or zx + pr > pw or zy + pr > ph:
                return None
            sub = p_norm[zy - pr:zy + pr, zx - pr:zx + pr]
            if idx_k == 1:
                sub = sub[:, ::-1]
            elif idx_k == 2:
                sub = sub[::-1, :]
            elif idx_k == 3:
                sub = sub[::-1, ::-1]
            stack[idx_k] = sub
        return stack

    @staticmethod
    def _score_4_patches_median(stack4: np.ndarray) -> Tuple[int, float]:
        sum_all = np.sum(stack4, axis=0, keepdims=True)
        diffs = []
        for k in range(4):
            others = np.delete(stack4, k, axis=0)
            med = (sum_all[0] - stack4[k]) - np.min(others, axis=0) - np.max(others, axis=0)
            diffs.append(float(np.mean(np.abs(stack4[k] - med))))
        s_d = sorted(diffs)
        return int(np.argmax(diffs)), s_d[-1] / (s_d[-2] + 1e-5)

    def _select_uniform_sample(self, verified_keys: set) -> set:
        n_ver = len(verified_keys)
        target_n = min(n_ver, max(self.cfg.min_sample_chips, int(round(n_ver * self.cfg.sample_ratio))))
        if target_n >= n_ver:
            return verified_keys
        v_list = sorted(verified_keys)
        step_s = n_ver / float(target_n)
        return {v_list[int(i * step_s)] for i in range(target_n)}

    def _step4_refine_corners_and_keys(
        self, full_gray: np.ndarray, nodes: dict, verified_keys: set,
        scale: float, ang: float, sh: float, sv: float, med_size: float,
        collect_debug: bool = False
    ) -> Tuple[int, List[int], float, List[ChipDebugInfo]]:
        H, W = full_gray.shape
        inv_scale = 1.0 / scale
        s_chip = med_size * inv_scale
        l_step = min(sh, sv) * inv_scale
        half_p = int(max(l_step * 0.62, s_chip * 0.95))
        half_chip = s_chip * 0.5

        span, r_start, r_end = int(half_chip * 0.72), max(2, int(half_chip * 0.45)), int(half_chip * 1.40)
        can_trace = (r_end - r_start >= 5)
        s_vals = np.arange(-span, span + 1, self.cfg.ray_step, dtype=np.float32) if can_trace else np.empty(0, dtype=np.float32)
        r_vals = np.arange(r_start, r_end, dtype=np.float32) if can_trace else np.empty(0, dtype=np.float32)
        if s_vals.size < 4:
            can_trace = False

        rad = math.radians(ang)
        vh = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)
        vv = np.array([-vh[1], vh[0]], dtype=np.float32)
        neg_vh, neg_vv = -vh, -vv

        illum_k = max(5, int(round(s_chip * 0.70)) | 1)
        pr = max(3, int(self.cfg.corner_patch_ratio * s_chip))
        offset_dist = pr * self.cfg.corner_offset_ratio
        max_dev_sq = (s_chip * 0.25) ** 2
        dx_h, dy_h = float(half_chip * vh[0]), float(half_chip * vh[1])
        dx_v, dy_v = float(half_chip * vv[0]), float(half_chip * vv[1])

        sampled_verified = self._select_uniform_sample(verified_keys)

        all_outer_stacks: List[np.ndarray] = []
        debug_chips: List[ChipDebugInfo] = []
        flat_chips_res_idx: List[int] = []
        flat_chips_vecs: List[np.ndarray] = []

        # В боевом режиме (collect_debug=False) обходим только sampled_verified, не трогая остальные узлы
        iter_items = nodes.items() if collect_debug else ((k, nodes[k]) for k in sampled_verified if k in nodes)

        for (gi, gj), (sx, sy) in iter_items:
            cx, cy = sx * inv_scale, sy * inv_scale
            ix, iy = int(round(cx)), int(round(cy))
            if ix - half_p < 0 or iy - half_p < 0 or ix + half_p >= W or iy + half_p >= H:
                continue

            pcx, pcy = float(cx - (ix - half_p)), float(cy - (iy - half_p))
            ideal = [
                (pcx - dx_h - dx_v, pcy - dy_h - dy_v),
                (pcx + dx_h - dx_v, pcy + dy_h - dy_v),
                (pcx + dx_h + dx_v, pcy + dy_h + dy_v),
                (pcx - dx_h + dx_v, pcy - dy_h + dy_v),
            ]
            ox_p, oy_p = float(ix - half_p), float(iy - half_p)

            if collect_debug and (gi, gj) not in sampled_verified:
                debug_chips.append(ChipDebugInfo(gi, gj, (cx, cy), [(ox_p + lx, oy_p + ly) for (lx, ly) in ideal], -1, 0.0))
                continue

            patch_f = cv2.GaussianBlur(full_gray[iy - half_p:iy + half_p, ix - half_p:ix + half_p], (3, 3), 0).astype(np.float32)

            if not can_trace:
                local_corners = ideal
            else:
                edges = (
                    self._find_first_outward_edge(patch_f, pcx, pcy, neg_vv, vh, s_vals, r_vals, r_start),
                    self._find_first_outward_edge(patch_f, pcx, pcy, vv, vh, s_vals, r_vals, r_start),
                    self._find_first_outward_edge(patch_f, pcx, pcy, neg_vh, vv, s_vals, r_vals, r_start),
                    self._find_first_outward_edge(patch_f, pcx, pcy, vh, vv, s_vals, r_vals, r_start),
                )
                if any(e is None for e in edges):
                    local_corners = ideal
                else:
                    l_top, l_bot, l_left, l_right = edges
                    cand = (
                        self._intersect_lines(l_top, l_left),
                        self._intersect_lines(l_top, l_right),
                        self._intersect_lines(l_bot, l_right),
                        self._intersect_lines(l_bot, l_left),
                    )
                    local_corners = [
                        c if ((c[0] - id_p[0]) ** 2 + (c[1] - id_p[1]) ** 2) <= max_dev_sq else id_p
                        for c, id_p in zip(cand, ideal)
                    ]

            p_norm = patch_f - cv2.boxFilter(patch_f, -1, (illum_k, illum_k), normalize=True)
            ext_stack = self._extract_oriented_corner_patches(p_norm, local_corners, pcx, pcy, pr, offset_dist)

            win_idx, score = -1, 0.0
            if ext_stack is not None:
                stds = np.std(ext_stack, axis=(1, 2), keepdims=True) + 5.0
                normed_stack = ext_stack / stds
                all_outer_stacks.append(normed_stack)
                if collect_debug:
                    flat_chips_res_idx.append(len(debug_chips))
                    flat_chips_vecs.append(normed_stack.reshape(4, -1))
                    win_idx, score = self._score_4_patches_median(ext_stack)

            if collect_debug:
                full_corners = [(ox_p + lx, oy_p + ly) for (lx, ly) in local_corners]
                debug_chips.append(ChipDebugInfo(gi, gj, (cx, cy), full_corners, win_idx, score))

        if len(all_outer_stacks) < 3:
            return -1, [0, 0, 0, 0], 0.0, debug_chips

        plate_corners = np.median(np.stack(all_outer_stacks, axis=0), axis=0)
        global_vote = self._score_4_patches_median(plate_corners)
        winner_idx = global_vote[0] if global_vote[1] > self.cfg.global_vote_min_score else -1

        # В боевом режиме (collect_debug=False) нам нужен только winner_idx — пропускаем поштучное голосование
        if not collect_debug:
            return winner_idx, [0, 0, 0, 0], 0.0, debug_chips

        chip_votes = [0, 0, 0, 0]
        if flat_chips_vecs:
            g_key_idx = global_vote[0]
            other_idxs = [m for m in range(4) if m != g_key_idx]
            master_key_v = plate_corners[g_key_idx].ravel()[None, None, :]
            master_reg_v = np.mean(plate_corners[other_idxs].reshape(3, -1), axis=0)[None, None, :]

            all_chips_arr = np.stack(flat_chips_vecs, axis=0)
            likeness = np.mean(np.abs(all_chips_arr - master_reg_v), axis=2) - np.mean(np.abs(all_chips_arr - master_key_v), axis=2)

            best_ks = np.argmax(likeness, axis=1)
            part = np.partition(likeness, -2, axis=1)
            top1, top2 = part[:, -1], part[:, -2]
            valid_mask = (top1 > 0.04) & ((top1 - top2) > 0.03)

            for idx_item in np.nonzero(valid_mask)[0]:
                bk = int(best_ks[idx_item])
                chip_votes[bk] += 1
                res_i = flat_chips_res_idx[idx_item]
                debug_chips[res_i].key_corner_idx = bk
                debug_chips[res_i].key_score = 1.0 + float(top1[idx_item] - top2[idx_item])

        if sum(chip_votes) == 0 and winner_idx >= 0:
            chip_votes[winner_idx] = 1
        if winner_idx < 0 and sum(chip_votes) > 0:
            winner_idx = int(np.argmax(chip_votes))

        tot_v = sum(chip_votes)
        confidence = (chip_votes[winner_idx] / tot_v) if (winner_idx >= 0 and tot_v > 0) else 0.0
        return winner_idx, chip_votes, confidence, debug_chips
