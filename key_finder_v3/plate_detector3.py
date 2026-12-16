from dataclasses import dataclass, field
from collections import deque
from typing import List, Tuple, Optional, Dict, Union
import math
import time
import cv2
import numpy as np

CORNER_NAMES = ("ВЕРХНИЙ ЛЕВЫЙ", "ВЕРХНИЙ ПРАВЫЙ", "НИЖНИЙ ЛЕВЫЙ", "НИЖНИЙ ПРАВЫЙ")
CORNER_CODES = ("TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT")
FOUR_PI = 4.0 * math.pi

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    njit = None
    HAS_NUMBA = False

if HAS_NUMBA:
    @njit(nogil=True, cache=True)
    def _trace_4_edges_njit(
        patch_f: np.ndarray,
        pcx: float,
        pcy: float,
        u_vec: np.ndarray,
        tan_vec: np.ndarray,
        s_vals: np.ndarray,
        r_vals: np.ndarray,
        soft_outlier_px: float,
        pts_buf: np.ndarray,
        r_hits_buf: np.ndarray,
        bx_buf: np.ndarray,
        by_buf: np.ndarray,
        counts_buf: np.ndarray,
    ) -> bool:
        h, w = patch_f.shape
        S = s_vals.shape[0]
        R = r_vals.shape[0]
        if S < 4 or R < 2:
            return False

        cy_i = int(round(pcy))
        cx_i = int(round(pcx))
        dark_thr = float(patch_f[cy_i, cx_i]) + 18.0
        r0 = float(r_vals[0])
        r1 = float(r_vals[R - 1])

        for e_idx in range(4):
            ux = u_vec[e_idx, 0]
            uy = u_vec[e_idx, 1]
            tx = tan_vec[e_idx, 0]
            ty = tan_vec[e_idx, 1]

            n_peaks = 0
            for si in range(S):
                sv = float(s_vals[si])
                bx = pcx + sv * tx
                by = pcy + sv * ty

                p0x = int(round(bx + r0 * ux))
                p1x = int(round(bx + r1 * ux))
                p0y = int(round(by + r0 * uy))
                p1y = int(round(by + r1 * uy))
                if p0x < 0 or p1x < 0 or p0x >= w or p1x >= w or p0y < 0 or p1y < 0 or p0y >= h or p1y >= h:
                    continue

                gmax = 0.0
                px_prev = int(round(bx + r0 * ux))
                py_prev = int(round(by + r0 * uy))
                v_prev = float(patch_f[py_prev, px_prev])

                for ri in range(1, R):
                    rv = float(r_vals[ri])
                    px_cur = int(round(bx + rv * ux))
                    py_cur = int(round(by + rv * uy))
                    v_cur = float(patch_f[py_cur, px_cur])
                    g = v_cur - v_prev
                    if g > gmax:
                        gmax = g
                    v_prev = v_cur

                thr_g = gmax * 0.45
                if thr_g < 8.0:
                    thr_g = 8.0

                px_prev = int(round(bx + r0 * ux))
                py_prev = int(round(by + r0 * uy))
                v_prev = float(patch_f[py_prev, px_prev])

                found_k = -1
                g_m1 = 0.0
                g_0 = 0.0
                g_p1 = 0.0

                for ri in range(1, R):
                    rv = float(r_vals[ri])
                    px_cur = int(round(bx + rv * ux))
                    py_cur = int(round(by + rv * uy))
                    v_cur = float(patch_f[py_cur, px_cur])
                    g = v_cur - v_prev
                    if g > thr_g and v_cur > dark_thr:
                        found_k = ri - 1
                        g_0 = g
                        if ri >= 2:
                            rv_m2 = float(r_vals[ri - 2])
                            v_m2 = float(patch_f[int(round(by + rv_m2 * uy)), int(round(bx + rv_m2 * ux))])
                            g_m1 = v_prev - v_m2
                        if ri + 1 < R:
                            rv_p1 = float(r_vals[ri + 1])
                            v_p1 = float(patch_f[int(round(by + rv_p1 * uy)), int(round(bx + rv_p1 * ux))])
                            g_p1 = v_p1 - v_cur
                        break
                    v_prev = v_cur

                if found_k < 0:
                    continue

                r_hit = float(r_vals[found_k]) + 0.5
                max_col = R - 2
                if 0 < found_k < max_col:
                    denom = g_m1 - 2.0 * g_0 + g_p1
                    if abs(denom) > 0.5e-4:
                        delta = 0.5 * (g_m1 - g_p1) / denom
                        if delta < -0.5:
                            delta = -0.5
                        elif delta > 0.5:
                            delta = 0.5
                        r_hit += delta

                r_hits_buf[n_peaks] = r_hit
                bx_buf[n_peaks] = bx
                by_buf[n_peaks] = by
                n_peaks += 1

            if n_peaks < 4:
                return False

            if soft_outlier_px > 0.0:
                med_r = float(np.median(r_hits_buf[:n_peaks]))
                w_idx = 0
                for k in range(n_peaks):
                    if abs(r_hits_buf[k] - med_r) <= soft_outlier_px:
                        r_hits_buf[w_idx] = r_hits_buf[k]
                        bx_buf[w_idx] = bx_buf[k]
                        by_buf[w_idx] = by_buf[k]
                        w_idx += 1
                if w_idx >= 4:
                    n_peaks = w_idx

            counts_buf[e_idx] = n_peaks
            for k in range(n_peaks):
                rh = r_hits_buf[k]
                pts_buf[e_idx, k, 0] = bx_buf[k] + rh * ux
                pts_buf[e_idx, k, 1] = by_buf[k] + rh * uy

        return True

    @njit(nogil=True, cache=True)
    def _fuse_3_zscores_u8_njit(
        gf: np.ndarray,
        m1: np.ndarray, sq1: np.ndarray,
        m2: np.ndarray, sq2: np.ndarray,
        m3: np.ndarray, sq3: np.ndarray,
        out_u8: np.ndarray,
    ) -> None:
        h, w = gf.shape
        for y in range(h):
            for x in range(w):
                g = gf[y, x]
                u1 = m1[y, x]
                v1 = sq1[y, x] - u1 * u1
                z1 = (g - u1) / (math.sqrt(v1 if v1 > 0.0 else 0.0) + 12.0)

                u2 = m2[y, x]
                v2 = sq2[y, x] - u2 * u2
                z2 = (g - u2) / (math.sqrt(v2 if v2 > 0.0 else 0.0) + 12.0)

                u3 = m3[y, x]
                v3 = sq3[y, x] - u3 * u3
                z3 = (g - u3) / (math.sqrt(v3 if v3 > 0.0 else 0.0) + 12.0)

                zm = z1 if z1 < z2 else z2
                if z3 < zm:
                    zm = z3

                val = zm * 45.0 + 140.0
                if val <= 0.0:
                    out_u8[y, x] = 0
                elif val >= 255.0:
                    out_u8[y, x] = 255
                else:
                    out_u8[y, x] = np.uint8(int(val))

    @njit(nogil=True, cache=True)
    def _extract_norm_corners_integral_njit(
        patch_f: np.ndarray,
        isum: np.ndarray,
        corners_xy: np.ndarray,
        pcx: float,
        pcy: float,
        pr: int,
        offset_dist: float,
        half_k: int,
        dst_slot: np.ndarray,
    ) -> bool:
        ph, pw = patch_f.shape
        d = 2 * pr
        inv_n = 1.0 / float(d * d)
        # Порядок углов в corners_xy: 0=TL, 1=TR, 2=BR, 3=BL -> в dst_slot: 0=TL, 1=TR, 2=BL, 3=BR
        order = (0, 1, 3, 2)

        for idx_k in range(4):
            ci = order[idx_k]
            px = corners_xy[ci, 0]
            py = corners_xy[ci, 1]
            vx = px - pcx
            vy = py - pcy
            nrm = math.hypot(vx, vy)
            if nrm < 1e-3:
                return False
            s_dir = offset_dist / nrm
            zx = int(round(px + vx * s_dir))
            zy = int(round(py + vy * s_dir))
            if zx - pr < 0 or zy - pr < 0 or zx + pr > pw or zy + pr > ph:
                return False

            y0 = zy - pr
            x0 = zx - pr
            sum_v = 0.0

            for dy in range(d):
                sy = y0 + dy
                fy = (d - 1 - dy) if (idx_k == 2 or idx_k == 3) else dy
                ya = sy - half_k if sy > half_k else 0
                yb = sy + half_k + 1 if sy + half_k + 1 < ph else ph
                row_h = float(yb - ya)

                for dx in range(d):
                    sx = x0 + dx
                    fx = (d - 1 - dx) if (idx_k == 1 or idx_k == 3) else dx
                    xa = sx - half_k if sx > half_k else 0
                    xb = sx + half_k + 1 if sx + half_k + 1 < pw else pw
                    area = row_h * float(xb - xa)
                    local_mean = (isum[yb, xb] - isum[ya, xb] - isum[yb, xa] + isum[ya, xa]) / area
                    val = patch_f[sy, sx] - local_mean
                    dst_slot[idx_k, fy, fx] = val
                    sum_v += val

            mean_v = sum_v * inv_n
            sq_v = 0.0
            for fy in range(d):
                for fx in range(d):
                    dv = dst_slot[idx_k, fy, fx] - mean_v
                    sq_v += dv * dv
            inv_std = 1.0 / (math.sqrt(sq_v * inv_n) + 5.0)
            for fy in range(d):
                for fx in range(d):
                    dst_slot[idx_k, fy, fx] *= inv_std

        return True


@dataclass(frozen=True)
class DetectorConfig:
    """Конфигурация детектора ориентации пластины."""
    image_format: str = "auto"                     # "auto" | "mono" | "bgr" | "rgb"
    expected_size: Optional[Tuple[int, int]] = None  # None ("auto") или (width, height) камеры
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


@dataclass
class ChipDebugInfo:
    grid_i: int
    grid_j: int
    center: Tuple[float, float]
    corners: List[Tuple[float, float]]
    key_corner_idx: int
    key_score: float


@dataclass
class ChipCrop:
    """Вырезка отдельного чипа для передачи во внешний алгоритм."""
    grid_i: int
    grid_j: int
    center: Tuple[float, float]
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) в координатах выбранного источника
    patch: np.ndarray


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
    roi_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    scale: float = 1.0


class PlateOrientationDetector:
    """Высокоскоростной детектор ориентации медных пластин с чипами."""

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.cfg = config or DetectorConfig()
        self._k3 = np.ones((3, 3), np.uint8)
        self._rect_kernels: Dict[int, np.ndarray] = {}
        self._step1_params_cache: Dict[Tuple[int, int], Tuple[Tuple[int, int], np.ndarray]] = {}
        self._buf_pool: Dict[str, np.ndarray] = {}
        self._last_roi_box: Optional[Tuple[int, int, int, int]] = None

        max_tiny = max(256, int(math.ceil(self.cfg.working_max_side / 4.0)) + 4)
        self._tiny_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)
        self._grad_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)
        self._dens_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)
        self._mask_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)

        step = self.cfg.max_grid_gap + 1
        self._bfs_offsets = [(di, dj) for di in range(-step, step + 1)
                             for dj in range(-step, step + 1) if di or dj]
        self._fixed_scale: Optional[float] = None
        self._fixed_small_wh: Optional[Tuple[int, int]] = None
        if self.cfg.expected_size is not None:
            ew, eh = self.cfg.expected_size
            sc = self.cfg.working_max_side / float(max(ew, eh))
            self._fixed_scale = sc
            self._fixed_small_wh = (max(16, int(round(ew * sc))), max(16, int(round(eh * sc))))

        if HAS_NUMBA:
            _w_patch = np.zeros((16, 16), dtype=np.float32)
            _w_u = np.array([[0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
            _w_t = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
            _w_s = np.arange(-2, 3, dtype=np.float32)
            _w_r = np.arange(2, 6, dtype=np.float32)
            _trace_4_edges_njit(
                _w_patch, 8.0, 8.0, _w_u, _w_t, _w_s, _w_r, 0.0,
                np.empty((4, 5, 2), np.float32), np.empty(5, np.float32),
                np.empty(5, np.float32), np.empty(5, np.float32),
                np.empty(4, np.intp),
            )
            _w_z = np.zeros((8, 8), dtype=np.float32)
            _fuse_3_zscores_u8_njit(_w_z, _w_z, _w_z, _w_z, _w_z, _w_z, _w_z, np.empty((8, 8), dtype=np.uint8))
            _w_isum4 = cv2.integral(_w_patch)
            _w_cxy = np.array([[4.0, 4.0], [12.0, 4.0], [12.0, 12.0], [4.0, 12.0]], dtype=np.float32)
            _extract_norm_corners_integral_njit(
                _w_patch, _w_isum4, _w_cxy, 8.0, 8.0, 2, 1.0, 2, np.empty((4, 4, 4), np.float32)
            )


    def _get_2d_buf(self, name: str, h: int, w: int, dtype: np.dtype) -> np.ndarray:
        buf = self._buf_pool.get(name)
        if buf is None or buf.shape[0] < h or buf.shape[1] < w:
            buf = np.empty((max(h, buf.shape[0] if buf is not None else 0),
                            max(w, buf.shape[1] if buf is not None else 0)), dtype=dtype)
            self._buf_pool[name] = buf
        return buf[:h, :w]

    # -------------------------------------------------------------------------
    # Публичный API и подготовка кадра
    # -------------------------------------------------------------------------
    def reset_tracking(self) -> None:
        self._last_roi_box = None

    def detect_orientation(self, image: Union[np.ndarray, str]) -> int:
        full_gray = self._prepare_gray(image)
        if full_gray is None:
            return -1
        small_gray, scale = self._resize_working(full_gray)
        sh_g, sw_g = small_gray.shape

        used_tracked = False
        if self.cfg.track_roi and self._last_roi_box is not None:
            lx, ly, lw, lh = self._last_roi_box
            pad_x, pad_y = int(lw * 0.15), int(lh * 0.15)
            x1 = lx - pad_x if lx > pad_x else 0
            y1 = ly - pad_y if ly > pad_y else 0
            x2 = min(sw_g, lx + lw + pad_x)
            y2 = min(sh_g, ly + lh + pad_y)
            roi_box = (x1, y1, x2 - x1, y2 - y1)
            used_tracked = True
        else:
            roi_box = self._step1_segment_plate_roi(small_gray)

        rx, ry, rw, rh = roi_box
        blobs, med_size, norm_roi = self._step2_extract_candidates(small_gray[ry:ry + rh, rx:rx + rw], (rx, ry))

        # Если трекинг промахнулся — делаем полный поиск через Шаг 1
        if used_tracked and len(blobs) < self.cfg.min_total_nodes:
            self._last_roi_box = None
            roi_box = self._step1_segment_plate_roi(small_gray)
            rx, ry, rw, rh = roi_box
            blobs, med_size, norm_roi = self._step2_extract_candidates(small_gray[ry:ry + rh, rx:rx + rw], (rx, ry))
            used_tracked = False

        if len(blobs) < self.cfg.min_total_nodes:
            self._last_roi_box = None
            return -1

        grid_res = self._step3_build_grid(blobs, med_size, small_gray, norm_roi, roi_box, raise_on_err=False)
        if grid_res is None and used_tracked:
            self._last_roi_box = None
            roi_box = self._step1_segment_plate_roi(small_gray)
            rx, ry, rw, rh = roi_box
            blobs, med_size, norm_roi = self._step2_extract_candidates(small_gray[ry:ry + rh, rx:rx + rw], (rx, ry))
            if len(blobs) < self.cfg.min_total_nodes:
                return -1
            grid_res = self._step3_build_grid(blobs, med_size, small_gray, norm_roi, roi_box, raise_on_err=False)

        if grid_res is None:
            self._last_roi_box = None
            return -1

        nodes, verified_keys, ang, sh, sv, _, _ = grid_res
        winner_idx, _, _, _ = self._step4_refine_corners_and_keys(
            full_gray, nodes, verified_keys, scale, ang, sh, sv, med_size, collect_debug=False
        )
        if winner_idx >= 0 and self.cfg.track_roi:
            # Обновляем плотный roi_box по реальным координатам найденных чипов
            xs = [pt[0] for pt in nodes.values()]
            ys = [pt[1] for pt in nodes.values()]
            margin = int(med_size * 1.4)
            nx1 = max(0, int(min(xs)) - margin)
            ny1 = max(0, int(min(ys)) - margin)
            nx2 = min(sw_g, int(max(xs)) + margin)
            ny2 = min(sh_g, int(max(ys)) + margin)
            self._last_roi_box = (nx1, ny1, nx2 - nx1, ny2 - ny1)
        elif winner_idx < 0:
            self._last_roi_box = None

        return winner_idx

    def detect_detailed(self, image: Union[np.ndarray, str]) -> DetectionReport:
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()
        full_gray = self._prepare_gray(image)
        if full_gray is None:
            return DetectionReport(success=False, winner_idx=-1, error_msg="Некорректное изображение или файл не найден")
        small_gray, scale = self._resize_working(full_gray)
        t1 = time.perf_counter()
        timings["1_load_resize"] = (t1 - t_start) * 1000.0
        roi_box = self._step1_segment_plate_roi(small_gray)
        rx, ry, rw, rh = roi_box
        blobs, med_size, norm_roi = self._step2_extract_candidates(small_gray[ry:ry + rh, rx:rx + rw], (rx, ry))
        t2 = time.perf_counter()
        timings["2_roi_and_blobs"] = (t2 - t1) * 1000.0
        if len(blobs) < self.cfg.min_total_nodes:
            timings["total"] = (t2 - t_start) * 1000.0
            timings["algo_only"] = timings["total"] - timings["1_load_resize"]
            return DetectionReport(False, -1, error_msg="Мало кандидатов", timings_ms=timings, roi_box=roi_box, scale=scale)
        try:
            nodes, verified_keys, ang, sh, sv, grid_shape, det_cnt = self._step3_build_grid(
                blobs, med_size, small_gray, norm_roi, roi_box, raise_on_err=True
            )
        except ValueError as exc:
            t3 = time.perf_counter()
            timings["3_build_grid"] = (t3 - t2) * 1000.0
            timings["total"] = (t3 - t_start) * 1000.0
            timings["algo_only"] = timings["total"] - timings["1_load_resize"]
            return DetectionReport(False, -1, error_msg=str(exc), timings_ms=timings, roi_box=roi_box, scale=scale)
        t3 = time.perf_counter()
        timings["3_build_grid"] = (t3 - t2) * 1000.0
        winner_idx, chip_votes, confidence, chips_debug = self._step4_refine_corners_and_keys(
            full_gray, nodes, verified_keys, scale, ang, sh, sv, med_size, collect_debug=True
        )
        t4 = time.perf_counter()
        timings["4_corners_and_keys"] = (t4 - t3) * 1000.0
        timings["total"] = (t4 - t_start) * 1000.0
        timings["algo_only"] = timings["total"] - timings["1_load_resize"]
        success = (len(nodes) >= self.cfg.min_total_nodes) and (winner_idx >= 0)
        return DetectionReport(
            success=success, winner_idx=winner_idx,
            corner_code=CORNER_CODES[winner_idx] if winner_idx >= 0 else "NONE",
            corner_name=CORNER_NAMES[winner_idx] if winner_idx >= 0 else "НЕ ОПРЕДЕЛЕНО",
            error_msg="" if success else "Не распознаны ключи",
            chip_votes=chip_votes, confidence=confidence, grid_shape=grid_shape,
            total_nodes=len(nodes), detected_nodes=det_cnt, timings_ms=timings,
            chips=chips_debug, roi_box=roi_box, scale=scale,
        )

    def extract_chip_crops(
        self,
        image: Union[np.ndarray, str],
        source: str = "original",          # "original" | "filtered"
        pad_ratio: float = 0.25,           # запас вокруг чипа (в долях от размера чипа)
        align: bool = False,               # True -> выровненный квадрат через warpPerspective
        output_size: Optional[Tuple[int, int]] = None,  # (w, h) при align=True или ресайзе
        only_verified: bool = True,        # True -> только реально подтверждённые чипы
    ) -> List[ChipCrop]:
        """Быстрое извлечение вырезок всех чипов на пластине (Шаги 1-3, без анализа ключей)."""
        full_gray = self._prepare_gray(image)
        if full_gray is None:
            return []
        small_gray, scale = self._resize_working(full_gray)
        roi_box = self._step1_segment_plate_roi(small_gray)
        rx, ry, rw, rh = roi_box
        blobs, med_size, norm_roi = self._step2_extract_candidates(
            small_gray[ry:ry + rh, rx:rx + rw], (rx, ry)
        )
        if len(blobs) < self.cfg.min_total_nodes:
            return []
        grid_res = self._step3_build_grid(
            blobs, med_size, small_gray, norm_roi, roi_box, raise_on_err=False
        )
        if grid_res is None:
            return []

        nodes, verified_keys, ang, _, _, _, _ = grid_res
        target_keys = verified_keys if only_verified else nodes.keys()

        if source == "filtered":
            src_img = norm_roi
            H, W = src_img.shape
            coord_scale = 1.0
            ox_shift, oy_shift = float(rx), float(ry)
            chip_size = med_size
        else:
            src_img = full_gray
            H, W = src_img.shape
            coord_scale = 1.0 / scale
            ox_shift, oy_shift = 0.0, 0.0
            chip_size = med_size * coord_scale

        half_side = chip_size * (0.5 + pad_ratio)
        rad = math.radians(ang)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        dst_pts = None
        if align:
            out_w, out_h = output_size or (max(16, int(round(2.0 * half_side))), max(16, int(round(2.0 * half_side))))
            dst_pts = np.array(
                [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
                dtype=np.float32,
            )

        crops: List[ChipCrop] = []
        for gi, gj in sorted(target_keys):
            sx, sy = nodes[(gi, gj)]
            cx = sx * coord_scale - ox_shift
            cy = sy * coord_scale - oy_shift

            if align and dst_pts is not None:
                dx_h, dy_h = half_side * cos_a, half_side * sin_a
                dx_v, dy_v = -half_side * sin_a, half_side * cos_a
                src_pts = np.array(
                    [
                        [cx - dx_h - dx_v, cy - dy_h - dy_v],
                        [cx + dx_h - dx_v, cy + dy_h - dy_v],
                        [cx + dx_h + dx_v, cy + dy_h + dy_v],
                        [cx - dx_h + dx_v, cy - dy_h + dy_v],
                    ],
                    dtype=np.float32,
                )
                M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                patch = cv2.warpPerspective(src_img, M, (out_w, out_h))
                x1, y1 = int(round(cx - half_side)), int(round(cy - half_side))
                x2, y2 = int(round(cx + half_side)), int(round(cy + half_side))
            else:
                r_int = max(4, int(round(half_side)))
                ix, iy = int(round(cx)), int(round(cy))
                x1 = max(0, ix - r_int)
                y1 = max(0, iy - r_int)
                x2 = min(W, ix + r_int)
                y2 = min(H, iy + r_int)
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                patch = src_img[y1:y2, x1:x2]
                if output_size is not None:
                    patch = cv2.resize(patch, output_size, interpolation=cv2.INTER_AREA)

            crops.append(ChipCrop(grid_i=gi, grid_j=gj, center=(cx, cy), bbox=(x1, y1, x2, y2), patch=patch))

        return crops

    def _prepare_gray(self, image: Union[np.ndarray, str]) -> Optional[np.ndarray]:
        if type(image) is np.ndarray:
            if image.ndim == 2:
                return image if image.size > 0 else None
            if image.size == 0:
                return None
            fmt = self.cfg.image_format
            if fmt == "mono" or image.shape[2] == 1:
                return image[:, :, 0]
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY if fmt == "rgb" else cv2.COLOR_BGR2GRAY)
        if isinstance(image, str):
            return cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if not isinstance(image, np.ndarray) or image.size == 0:
            return None
        return image if image.ndim == 2 else image[:, :, 0]

    def _resize_working(self, full_gray: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = full_gray.shape
        if self._fixed_scale is not None and self._fixed_small_wh is not None and (w, h) == self.cfg.expected_size:
            return cv2.resize(full_gray, self._fixed_small_wh, interpolation=cv2.INTER_AREA), self._fixed_scale
        scale = self.cfg.working_max_side / float(h if h >= w else w)
        return cv2.resize(full_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale

    def _get_rect_kernel(self, k: int) -> np.ndarray:
        kern = self._rect_kernels.get(k)
        if kern is None:
            kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            self._rect_kernels[k] = kern
        return kern

    # -------------------------------------------------------------------------
    # Шаг 1: Сегментация ROI пластины
    # -------------------------------------------------------------------------
    def _step1_segment_plate_roi(self, gray_small: np.ndarray) -> Tuple[int, int, int, int]:
        h, w = gray_small.shape
        ds = 4
        hs, ws = max(16, h // ds), max(16, w // ds)
        if hs <= self._tiny_buf.shape[0] and ws <= self._tiny_buf.shape[1]:
            tiny, grad = self._tiny_buf[:hs, :ws], self._grad_buf[:hs, :ws]
            density, mask = self._dens_buf[:hs, :ws], self._mask_buf[:hs, :ws]
        else:
            tiny = np.empty((hs, ws), dtype=np.uint8)
            grad = np.empty((hs, ws), dtype=np.uint8)
            density = np.empty((hs, ws), dtype=np.uint8)
            mask = np.empty((hs, ws), dtype=np.uint8)

        cv2.resize(gray_small, (ws, hs), dst=tiny, interpolation=cv2.INTER_AREA)
        cv2.morphologyEx(tiny, cv2.MORPH_GRADIENT, self._k3, dst=grad)

        params = self._step1_params_cache.get((hs, ws))
        if params is None:
            m_side = hs if hs <= ws else ws
            blur_k = max(5, int(m_side * 0.055) | 1)
            close_k = max(5, int(m_side * 0.04) | 1)
            params = ((blur_k, blur_k), self._get_rect_kernel(close_k))
            self._step1_params_cache[(hs, ws)] = params
        blur_ksize, close_kern = params

        cv2.boxFilter(grad, -1, blur_ksize, dst=density, normalize=True)
        otsu_t, _ = cv2.threshold(density, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cv2.threshold(density, otsu_t * 0.55, 255, cv2.THRESH_BINARY, dst=mask)
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kern, dst=mask)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return (0, 0, w, h)
        if len(cnts) == 1:
            best_cnt = cnts[0]
        else:
            area_fn = cv2.contourArea
            best_cnt = cnts[0]
            best_a = area_fn(best_cnt)
            for c in cnts[1:]:
                a = area_fn(c)
                if a > best_a:
                    best_a, best_cnt = a, c

        x, y, bw, bh = cv2.boundingRect(best_cnt)
        x, y, bw, bh = x * ds, y * ds, bw * ds, bh * ds
        px, py = int(bw * 0.04), int(bh * 0.04)
        x1 = x - px if x > px else 0
        y1 = y - py if y > py else 0
        x2 = min(w, x + bw + px)
        y2 = min(h, y + bh + py)
        rw, rh = x2 - x1, y2 - y1
        return (x1, y1, rw, rh) if (rw >= 30 and rh >= 30) else (0, 0, w, h)

    # -------------------------------------------------------------------------
    # Шаг 2: Поиск кандидатов-чипов
    # -------------------------------------------------------------------------
    @staticmethod
    def _compute_zscore_box_f32(
        gray_roi: np.ndarray, gf: np.ndarray, k: int,
        mean_buf: np.ndarray, sq_buf: np.ndarray, var_buf: np.ndarray
    ) -> np.ndarray:
        k_odd = max(7, int(k) | 1)
        cv2.boxFilter(gray_roi, cv2.CV_32F, (k_odd, k_odd), dst=mean_buf, normalize=True)
        cv2.sqrBoxFilter(gray_roi, cv2.CV_32F, (k_odd, k_odd), dst=sq_buf, normalize=True)
        np.multiply(mean_buf, mean_buf, out=var_buf)
        np.subtract(sq_buf, var_buf, out=var_buf)
        np.maximum(var_buf, 0.0, out=var_buf)
        np.sqrt(var_buf, out=var_buf)
        var_buf += 12.0
        np.subtract(gf, mean_buf, out=mean_buf)
        np.divide(mean_buf, var_buf, out=mean_buf)
        return mean_buf

    @staticmethod
    def _compute_zscore_box(
        gf: np.ndarray, gf_sq: np.ndarray, k: int,
        mean_buf: np.ndarray, sq_buf: np.ndarray, var_buf: np.ndarray, out_u8: np.ndarray
    ) -> None:
        k_odd = max(7, int(k) | 1)
        cv2.boxFilter(gf, -1, (k_odd, k_odd), dst=mean_buf, normalize=True)
        cv2.boxFilter(gf_sq, -1, (k_odd, k_odd), dst=sq_buf, normalize=True)
        np.multiply(mean_buf, mean_buf, out=var_buf)
        np.subtract(sq_buf, var_buf, out=var_buf)
        np.maximum(var_buf, 0.0, out=var_buf)
        np.sqrt(var_buf, out=var_buf)
        var_buf += 12.0
        np.subtract(gf, mean_buf, out=mean_buf)
        np.divide(mean_buf, var_buf, out=mean_buf)
        mean_buf *= 45.0
        mean_buf += 140.0
        np.clip(mean_buf, 0.0, 255.0, out=mean_buf)
        np.copyto(out_u8, mean_buf, casting="unsafe")

    def _build_norm_roi(self, gray_roi: np.ndarray) -> np.ndarray:
        h, w = gray_roi.shape
        gf = self._get_2d_buf("s2_gf", h, w, np.float32)
        np.copyto(gf, gray_roi)

        s_base = max(15, int((h if h <= w else w) * 0.14) | 1)
        sc0 = max(11, int(s_base * 0.60))
        sc1 = s_base
        sc2 = int(s_base * 1.75)

        acc_u8 = self._get_2d_buf("s2_acc_u8", h, w, np.uint8)
        norm_out = self._get_2d_buf("s2_norm_out", h, w, np.uint8)

        if HAS_NUMBA:
            k1 = sc0 | 1
            k2 = sc1 | 1
            k3 = max(15, sc2 | 1)
            m1 = self._get_2d_buf("s2_m1", h, w, np.float32)
            sq1 = self._get_2d_buf("s2_sq1", h, w, np.float32)
            m2 = self._get_2d_buf("s2_m2", h, w, np.float32)
            sq2 = self._get_2d_buf("s2_sq2", h, w, np.float32)
            m3 = self._get_2d_buf("s2_m3", h, w, np.float32)
            sq3 = self._get_2d_buf("s2_sq3", h, w, np.float32)

            cv2.boxFilter(gray_roi, cv2.CV_32F, (k1, k1), dst=m1, normalize=True)
            cv2.sqrBoxFilter(gray_roi, cv2.CV_32F, (k1, k1), dst=sq1, normalize=True)
            cv2.boxFilter(gray_roi, cv2.CV_32F, (k2, k2), dst=m2, normalize=True)
            cv2.sqrBoxFilter(gray_roi, cv2.CV_32F, (k2, k2), dst=sq2, normalize=True)
            cv2.boxFilter(gray_roi, cv2.CV_32F, (k3, k3), dst=m3, normalize=True)
            cv2.sqrBoxFilter(gray_roi, cv2.CV_32F, (k3, k3), dst=sq3, normalize=True)

            _fuse_3_zscores_u8_njit(gf, m1, sq1, m2, sq2, m3, sq3, acc_u8)
        else:
            gf_sq = self._get_2d_buf("s2_gf_sq", h, w, np.float32)
            mean_buf = self._get_2d_buf("s2_mean", h, w, np.float32)
            sq_buf = self._get_2d_buf("s2_sq", h, w, np.float32)
            var_buf = self._get_2d_buf("s2_var", h, w, np.float32)
            tmp_u8 = self._get_2d_buf("s2_tmp_u8", h, w, np.uint8)

            np.multiply(gf, gf, out=gf_sq)
            self._compute_zscore_box(gf, gf_sq, sc0, mean_buf, sq_buf, var_buf, acc_u8)
            self._compute_zscore_box(gf, gf_sq, sc1, mean_buf, sq_buf, var_buf, tmp_u8)
            cv2.min(acc_u8, tmp_u8, dst=acc_u8)
            self._compute_zscore_box(gf, gf_sq, sc2, mean_buf, sq_buf, var_buf, tmp_u8)
            cv2.min(acc_u8, tmp_u8, dst=acc_u8)

        cv2.GaussianBlur(acc_u8, (5, 5), 0, dst=norm_out)
        return norm_out


    def _collect_blobs(
        self, th: np.ndarray, min_area: float, max_area: float, ox: int, oy: int
    ) -> Tuple[List[Tuple[float, float, float]], List[float]]:
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs: List[Tuple[float, float, float]] = []
        sizes: List[float] = []
        min_c, max_c, max_ar = self.cfg.min_compactness, self.cfg.max_compactness, self.cfg.max_aspect_ratio
        max_bbox_ar = max_ar * 1.5 + 0.5
        arc_fn, rect_fn = cv2.arcLength, cv2.minAreaRect
        bbox_fn, mom_fn, sqrt_fn = cv2.boundingRect, cv2.moments, math.sqrt

        for c in cnts:
            if len(c) < 5:
                continue
            _, _, bw, bh = bbox_fn(c)
            if bw * bh <= min_area or bw > bh * max_bbox_ar or bh > bw * max_bbox_ar:
                continue
            M = mom_fn(c)
            area = M["m00"]
            if not (min_area < area < max_area):
                continue
            perim = arc_fn(c, True)
            if perim <= 0.0:
                continue
            p2 = perim * perim
            four_pi_a = FOUR_PI * area
            if not (min_c * p2 < four_pi_a < max_c * p2):
                continue
            rw, rh = rect_fn(c)[1]
            if rw < 1.0 or rh < 1.0 or rw > rh * max_ar or rh > rw * max_ar:
                continue
            inv = 1.0 / area
            sz = sqrt_fn(area)
            blobs.append((ox + M["m10"] * inv, oy + M["m01"] * inv, sz))
            sizes.append(sz)
        return blobs, sizes

    def _step2_extract_candidates(
        self, gray_roi: np.ndarray, offset_xy: Tuple[int, int]
    ) -> Tuple[List[Tuple[float, float, float]], float, np.ndarray]:
        h, w = gray_roi.shape
        ox, oy = offset_xy
        short_side = float(h if h <= w else w)
        min_s, max_s = max(5.0, short_side / 24.0), max(18.0, short_side / 1.6)
        min_area, max_area = min_s * min_s, max_s * max_s
        norm_roi = self._build_norm_roi(gray_roi)
        otsu_val, _ = cv2.threshold(norm_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        th_buf = self._get_2d_buf("s2_th", h, w, np.uint8)
        best_uniform: List[Tuple[float, float, float]] = []
        best_med = (min_s + max_s) * 0.35
        tol = self.cfg.size_tolerance
        lo_k, hi_k = 1.0 - tol, 1.0 + tol
        for factor in self.cfg.otsu_factors:
            cv2.threshold(norm_roi, otsu_val * factor, 255, cv2.THRESH_BINARY_INV, dst=th_buf)
            blobs, sizes = self._collect_blobs(th_buf, min_area, max_area, ox, oy)
            if len(blobs) < 4:
                continue
            med_s = float(np.median(sizes))
            lo_s, hi_s = lo_k * med_s, hi_k * med_s
            uniform = [b for b in blobs if lo_s < b[2] < hi_s]
            if len(uniform) > len(best_uniform):
                best_uniform, best_med = uniform, med_s
        return best_uniform, best_med, norm_roi

    # -------------------------------------------------------------------------
    # Шаг 3: Построение и реконструкция сетки чипов
    # -------------------------------------------------------------------------
    def _extract_largest_cluster(
        self, raw_nodes: dict, ox0: float, oy0: float,
        sh: float, sv: float, vhx: float, vhy: float, vvx: float, vvy: float
    ) -> dict:
        max_d2 = ((sh if sh <= sv else sv) * self.cfg.node_snap_ratio) ** 2
        sh_vx, sh_vy, sv_vx, sv_vy = sh * vhx, sh * vhy, sv * vvx, sv * vvy
        valid = {}
        min_i = min_j = 10**9
        max_i = max_j = -10**9
        for ij, pt in raw_nodes.items():
            i, j = ij
            dx = pt[0] - (ox0 + i * sh_vx + j * sv_vx)
            dy = pt[1] - (oy0 + i * sh_vy + j * sv_vy)
            if dx * dx + dy * dy <= max_d2:
                valid[ij] = pt
                if i < min_i: min_i = i
                if i > max_i: max_i = i
                if j < min_j: min_j = j
                if j > max_j: max_j = j
        if not valid:
            return {}
        if self.cfg.max_grid_gap == 1:
            occ = np.zeros((max_j - min_j + 1, max_i - min_i + 1), dtype=np.uint8)
            for i, j in valid:
                occ[j - min_j, i - min_i] = 1
            num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
            if num_lbl <= 1:
                return {}
            best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            return {ij: pt for ij, pt in valid.items() if labels[ij[1] - min_j, ij[0] - min_i] == best_lbl}

        offsets = self._bfs_offsets
        unvisited = set(valid.keys())
        best_cluster = set()
        popleft, append = deque.popleft, deque.append
        while unvisited:
            start = next(iter(unvisited))
            cluster = {start}
            q = deque((start,))
            unvisited.remove(start)
            while q:
                ci, cj = popleft(q)
                for di, dj in offsets:
                    nb = (ci + di, cj + dj)
                    if nb in unvisited:
                        unvisited.remove(nb)
                        cluster.add(nb)
                        append(q, nb)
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
        rx2, ry2 = rx + rw, ry + rh
        h, w = small_gray.shape
        n_tmpl = min(14, max(3, int(round(len(nodes) * 0.40))))
        side = 2 * r + 1
        crops_buf = np.empty((n_tmpl, side, side), dtype=np.uint8)
        cnt = 0
        for px, py in nodes.values():
            if cnt >= n_tmpl:
                break
            ix, iy = int(round(px)), int(round(py))
            x1, y1, x2, y2 = ix - r, iy - r, ix + r + 1, iy + r + 1
            if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                continue
            crops_buf[cnt] = norm_roi[y1 - ry:y2 - ry, x1 - rx:x2 - rx] if (x1 >= rx and y1 >= ry and x2 <= rx2 and y2 <= ry2) else small_gray[y1:y2, x1:x2]
            cnt += 1
        if cnt < 3:
            return None
        sub_crops = crops_buf[:cnt]
        mid = cnt >> 1
        if cnt & 1:
            return np.partition(sub_crops, mid, axis=0)[mid]
        p = np.partition(sub_crops, (mid - 1, mid), axis=0)
        return ((p[mid - 1].astype(np.uint16) + p[mid].astype(np.uint16)) >> 1).astype(np.uint8)

    def _probe_local_chip(
        self, small_gray: np.ndarray, norm_roi: np.ndarray,
        rx: int, ry: int, rx2: int, ry2: int, w: int, h: int,
        px: int, py: int, r: int, min_a: float, max_a: float, max_r_sq: float,
        chip_tmpl: Optional[np.ndarray], is_inner: bool, soft_inner_probe: bool
    ) -> Optional[Tuple[float, float]]:
        x1 = px - r if px > r else 0
        y1 = py - r if py > r else 0
        x2, y2 = min(w, px + r), min(h, py + r)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return None
        roi = norm_roi[y1 - ry:y2 - ry, x1 - rx:x2 - rx] if (x1 >= rx and y1 >= ry and x2 <= rx2 and y2 <= ry2) else small_gray[y1:y2, x1:x2]
        soft = is_inner and soft_inner_probe
        min_v, max_v, _, _ = cv2.minMaxLoc(roi)
        if (int(max_v) - int(min_v)) < (16 if soft else 22):
            return None
        otsu_loc, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, lt = cv2.threshold(roi, otsu_loc * 0.88, 255, cv2.THRESH_BINARY_INV)
        comp_thr = 0.35 if soft else 0.45
        lc, _ = cv2.findContours(lt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_fn, arc_fn, mom_fn = cv2.contourArea, cv2.arcLength, cv2.moments
        for c in lc:
            if len(c) < 5:
                continue
            a = area_fn(c)
            if not (min_a < a < max_a):
                continue
            per = arc_fn(c, True)
            if per > 0.0 and (FOUR_PI * a) > comp_thr * (per * per):
                M = mom_fn(c)
                m00 = M["m00"]
                if m00 > 0.0:
                    inv = 1.0 / m00
                    cx, cy = x1 + M["m10"] * inv, y1 + M["m01"] * inv
                    if (cx - px) ** 2 + (cy - py) ** 2 < max_r_sq:
                        return (cx, cy)
        if chip_tmpl is not None and roi.shape[0] >= chip_tmpl.shape[0] and roi.shape[1] >= chip_tmpl.shape[1]:
            _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(roi, chip_tmpl, cv2.TM_CCOEFF_NORMED))
            if max_val > (0.48 if soft else 0.62):
                cx = float(x1 + max_loc[0] + chip_tmpl.shape[1] * 0.5)
                cy = float(y1 + max_loc[1] + chip_tmpl.shape[0] * 0.5)
                if (cx - px) ** 2 + (cy - py) ** 2 < max_r_sq:
                    return (cx, cy)
        return None

    @staticmethod
    def _predict_nb(
        i: int, j: int, nodes: dict, perspective_pred: bool,
        ox0: float, oy0: float, sh_vx: float, sh_vy: float, sv_vx: float, sv_vy: float
    ) -> Tuple[float, float]:
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb1 = (i + di, j + dj)
            if nb1 in nodes:
                if perspective_pred and (i + 2 * di, j + 2 * dj) in nodes:
                    x1, y1 = nodes[nb1]
                    x2, y2 = nodes[(i + 2 * di, j + 2 * dj)]
                    return (2.0 * x1 - x2, 2.0 * y1 - y2)
                nx, ny = nodes[nb1]
                return (nx - di * sh_vx - dj * sv_vx, ny - di * sh_vy - dj * sv_vy)
        return (ox0 + i * sh_vx + j * sv_vx, oy0 + i * sh_vy + j * sv_vy)

    def _step3_build_grid(
        self, blobs: List[Tuple[float, float, float]], med_size: float,
        small_gray: np.ndarray, norm_roi: np.ndarray, roi_box: Tuple[int, int, int, int],
        raise_on_err: bool = False
    ):
        cfg = self.cfg
        P = np.array([(b[0], b[1]) for b in blobs], dtype=np.float32)
        diff = P[None, :, :] - P[:, None, :]
        d2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        np.fill_diagonal(d2, np.inf)
        deltas = P[np.argmin(d2, axis=1)] - P
        ang = float(np.median(((np.degrees(np.arctan2(deltas[:, 1], deltas[:, 0])) + 45.0) % 90.0) - 45.0))
        # if P.shape[0] >= 4:
        #     Pc = P - np.mean(P, axis=0)
        #     cov = Pc.T @ Pc
        #     eigvals, eigvecs = np.linalg.eigh(cov)
        #     lx, ly = float(eigvecs[0, 1]), float(eigvecs[1, 1])
        #     if lx < 0.0:
        #         lx, ly = -lx, -ly
        #     major_ang = math.degrees(math.atan2(ly, lx))
        #     # Выбираем из (ang, ang+90, ang-90) угол, ближайший к длинной оси пластины
        #     best_a = ang
        #     best_diff = abs(((ang - major_ang + 180.0) % 360.0) - 180.0)
        #     for cand_a in (ang - 90.0, ang + 90.0):
        #         d = abs(((cand_a - major_ang + 180.0) % 360.0) - 180.0)
        #         if d < best_diff:
        #             best_diff = d
        #             best_a = cand_a
        #     ang = best_a
        rad = math.radians(ang)
        vhx, vhy = float(math.cos(rad)), float(math.sin(rad))
        vvx, vvy = -vhy, vhx
        vh = np.array([vhx, vhy], dtype=np.float32)
        vv = np.array([vvx, vvy], dtype=np.float32)
        ph, pv = diff @ vh, diff @ vv
        min_h = np.min(np.where((ph > 0.0) & (np.abs(pv) < 0.25 * ph), ph, np.inf), axis=1)
        min_v = np.min(np.where((pv > 0.0) & (np.abs(ph) < 0.25 * pv), pv, np.inf), axis=1)
        hs, vs = min_h[np.isfinite(min_h)], min_v[np.isfinite(min_v)]
        sh = float(np.median(hs)) if hs.size > 0 else med_size * 1.8
        sv = float(np.median(vs)) if vs.size > 0 else med_size * 1.8
        uv = np.column_stack([P @ vh / sh, P @ vv / sv])
        ij = np.round(uv - np.median(uv % 1.0, axis=0)).astype(int)
        basis = np.array([[sh * vhx, sh * vhy], [sv * vvx, sv * vvy]], dtype=np.float32)
        O = np.median(P - ij @ basis, axis=0)
        ox0, oy0 = float(O[0]), float(O[1])
        raw_nodes = {(c[0], c[1]): (p[0], p[1]) for c, p in zip(ij.tolist(), P.tolist())}
        nodes = self._extract_largest_cluster(raw_nodes, ox0, oy0, sh, sv, vhx, vhy, vvx, vvy)
        if len(nodes) < cfg.min_total_nodes:
            if raise_on_err:
                raise ValueError("Не удалось выделить связный кластер сетки")
            return None

        it_keys = iter(nodes.keys())
        min_i, min_j = next(it_keys)
        max_i, max_j = min_i, min_j
        for ki, kj in it_keys:
            if ki < min_i: min_i = ki
            elif ki > max_i: max_i = ki
            if kj < min_j: min_j = kj
            elif kj > max_j: max_j = kj

        r_probe = int((sh if sh <= sv else sv) * 0.46)
        min_a, max_a = (0.55 * med_size) ** 2, (1.42 * med_size) ** 2
        max_r_sq = (r_probe * 0.60) ** 2
        verified_keys = set(nodes.keys())
        init_cap = (max_i - min_i + 1) * (max_j - min_j + 1)
        soft_inner, persp_pred = cfg.soft_inner_probe, cfg.perspective_pred
        need_tmpl = (len(nodes) < init_cap * 0.90) or soft_inner
        chip_tmpl = self._build_median_chip_template(small_gray, norm_roi, roi_box, nodes, med_size) if need_tmpl else None

        rx, ry, rw, rh = roi_box
        rx2, ry2 = rx + rw, ry + rh
        sg_h, sg_w = small_gray.shape
        sh_vx, sh_vy, sv_vx, sv_vy = sh * vhx, sh * vhy, sv * vvx, sv * vvy
        probe_cache: Dict[Tuple[int, int, bool], Optional[Tuple[float, float]]] = {}
        probe_fn, pred_fn = self._probe_local_chip, self._predict_nb

        def probe(px_f: float, py_f: float, inner: bool) -> Optional[Tuple[float, float]]:
            key = (int(px_f), int(py_f), inner)
            if key not in probe_cache:
                probe_cache[key] = probe_fn(
                    small_gray, norm_roi, rx, ry, rx2, ry2, sg_w, sg_h,
                    key[0], key[1], r_probe, min_a, max_a, max_r_sq, chip_tmpl, inner, soft_inner
                )
            return probe_cache[key]

        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                if (i, j) not in nodes:
                    px, py = pred_fn(i, j, nodes, persp_pred, ox0, oy0, sh_vx, sh_vy, sv_vx, sv_vy)
                    pt = probe(px, py, True)
                    if pt is not None:
                        nodes[(i, j)] = pt
                        verified_keys.add((i, j))

        max_cols, fill_ratio = cfg.max_grid_cols, cfg.line_fill_ratio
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
                    px, py = pred_fn(cand_i, j, nodes, persp_pred, ox0, oy0, sh_vx, sh_vy, sv_vx, sv_vy)
                    pt = probe(px, py, False)
                    if pt is not None:
                        found[(cand_i, j)] = pt
                if len(found) >= req_j:
                    nodes.update(found)
                    verified_keys.update(found.keys())
                    if is_plus: max_i = cand_i
                    else: min_i = cand_i
                    expanded = True
            req_i = max(2, int(math.ceil((max_i - min_i + 1) * fill_ratio)))
            for cand_j, is_plus in ((max_j + 1, True), (min_j - 1, False)):
                if (max_j - min_j + 2) > max_cols:
                    continue
                found = {}
                for i in range(min_i, max_i + 1):
                    px, py = pred_fn(i, cand_j, nodes, persp_pred, ox0, oy0, sh_vx, sh_vy, sv_vx, sv_vy)
                    pt = probe(px, py, False)
                    if pt is not None:
                        found[(i, cand_j)] = pt
                if len(found) >= req_i:
                    nodes.update(found)
                    verified_keys.update(found.keys())
                    if is_plus: max_j = cand_j
                    else: min_j = cand_j
                    expanded = True
            if not expanded:
                break

        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                if (i, j) not in nodes:
                    px, py = pred_fn(i, j, nodes, persp_pred, ox0, oy0, sh_vx, sh_vy, sv_vx, sv_vy)
                    pt = probe(px, py, True)
                    if pt is not None:
                        nodes[(i, j)] = pt
                        verified_keys.add((i, j))
                    else:
                        nodes[(i, j)] = (px, py)

        rows, cols = max_j - min_j + 1, max_i - min_i + 1
        min_rc = rows if rows <= cols else cols
        max_rc = cols if rows <= cols else rows
        if not (cfg.min_grid_rows <= min_rc <= cfg.max_grid_rows and cfg.min_grid_cols <= max_rc <= cfg.max_grid_cols):
            if raise_on_err:
                raise ValueError(f"Сетка {rows}x{cols} вне допустимого диапазона")
            return None
        return nodes, verified_keys, ang, sh, sv, (rows, cols), len(verified_keys)

    # -------------------------------------------------------------------------
    # Шаг 4: Субпиксельные углы и распознавание ключей
    # -------------------------------------------------------------------------
    @staticmethod
    def _intersect_4_edges(
        l_top: List[float], l_bot: List[float], l_left: List[float], l_right: List[float]
    ) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        vx1_0, vy1_0, x1_0, y1_0 = l_top
        vx1_1, vy1_1, x1_1, y1_1 = l_bot
        vx2_0, vy2_0, x2_0, y2_0 = l_left
        vx2_1, vy2_1, x2_1, y2_1 = l_right
        res = []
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

    @staticmethod
    def _find_4_outward_edges(
        patch_f: np.ndarray, patch_flat: np.ndarray, pcx: float, pcy: float,
        geom4: tuple, r_mid_vals: np.ndarray, soft_outlier_px: float, scratch4: tuple
    ) -> Optional[Tuple[List[float], List[float], List[float], List[float]]]:
        fit_fn, huber = cv2.fitLine, cv2.DIST_HUBER

        if HAS_NUMBA:
            u_arr, tan_arr, s_vals, r_vals = geom4
            pts_buf4, r_hits_buf, bx_buf, by_buf, counts_buf = scratch4
            ok = _trace_4_edges_njit(
                patch_f, pcx, pcy, u_arr, tan_arr, s_vals, r_vals,
                soft_outlier_px, pts_buf4, r_hits_buf, bx_buf, by_buf, counts_buf
            )
            if not ok:
                return None
            return (
                fit_fn(pts_buf4[0, :counts_buf[0]], huber, 0, 0.01, 0.01).ravel().tolist(),
                fit_fn(pts_buf4[1, :counts_buf[1]], huber, 0, 0.01, 0.01).ravel().tolist(),
                fit_fn(pts_buf4[2, :counts_buf[2]], huber, 0, 0.01, 0.01).ravel().tolist(),
                fit_fn(pts_buf4[3, :counts_buf[3]], huber, 0, 0.01, 0.01).ravel().tolist(),
            )

        # Точный fallback на чистый NumPy из базовой версии (100% совпадение без Numba)
        h, w = patch_f.shape
        dark_val = float(patch_f[int(round(pcy)), int(round(pcx))])
        buf_x, buf_y, idx_buf, grad_buf, cond_buf, cond2_buf, pts_buf, arange_s = scratch4
        lines_out: List[List[float]] = []

        for ux, uy, tan_x, tan_y, ray_x, ray_y, ex0, ex1, ey0, ey1 in geom4:
            base_x = pcx + tan_x
            base_y = pcy + tan_y
            bx_1d = base_x[:, 0]
            by_1d = base_y[:, 0]
            p0x = np.rint(bx_1d + ex0)
            p1x = np.rint(bx_1d + ex1)
            p0y = np.rint(by_1d + ey0)
            p1y = np.rint(by_1d + ey1)
            ray_ok = (p0x >= 0) & (p1x >= 0) & (p0x < w) & (p1x < w) & (p0y >= 0) & (p1y >= 0) & (p0y < h) & (p1y < h)
            if np.count_nonzero(ray_ok) < 4:
                return None
            np.add(base_x, ray_x, out=buf_x)
            np.rint(buf_x, out=buf_x)
            np.add(base_y, ray_y, out=buf_y)
            np.rint(buf_y, out=buf_y)
            np.copyto(idx_buf, buf_y, casting="unsafe")
            idx_buf *= w
            idx_buf += buf_x.astype(np.intp)
            profs = patch_flat[idx_buf[ray_ok]]
            bx = bx_1d[ray_ok]
            by = by_1d[ray_ok]
            n = profs.shape[0]
            grads = grad_buf[:n]
            np.subtract(profs[:, 1:], profs[:, :-1], out=grads)
            gmax = np.max(grads, axis=1, keepdims=True)
            gmax *= 0.45
            np.maximum(gmax, 8.0, out=gmax)
            cond = cond_buf[:n]
            cond2 = cond2_buf[:n]
            np.greater(grads, gmax, out=cond)
            np.greater(profs[:, 1:], dark_val + 18.0, out=cond2)
            np.logical_and(cond, cond2, out=cond)
            has_peak = np.any(cond, axis=1)
            if np.count_nonzero(has_peak) < 4:
                return None
            g_val = grads[has_peak]
            first_idx = np.argmax(cond[has_peak], axis=1)
            bx_v = bx[has_peak]
            by_v = by[has_peak]
            n_valid = first_idx.size
            max_col = g_val.shape[1] - 1
            mid = (first_idx > 0) & (first_idx < max_col)
            r_hits = r_mid_vals[first_idx]
            if np.any(mid):
                row_ar = arange_s[:n_valid]
                im1 = np.clip(first_idx - 1, 0, max_col)
                ip1 = np.clip(first_idx + 1, 0, max_col)
                gm1 = g_val[row_ar, im1]
                g0 = g_val[row_ar, first_idx]
                gp1 = g_val[row_ar, ip1]
                denom = gm1 - 2.0 * g0 + gp1
                safe = mid & (np.abs(denom) > 0.5e-4)
                sub = np.where(safe, np.clip(0.5 * (gm1 - gp1) / np.where(safe, denom, 1.0), -0.5, 0.5), 0.0)
                r_hits = r_hits + sub
            if soft_outlier_px > 0.0:
                med_r = float(np.median(r_hits))
                inliers = np.abs(r_hits - med_r) <= soft_outlier_px
                if np.count_nonzero(inliers) >= 4:
                    r_hits = r_hits[inliers]
                    bx_v = bx_v[inliers]
                    by_v = by_v[inliers]
            n_pts = r_hits.size
            pts = pts_buf[:n_pts]
            pts[:, 0] = bx_v + r_hits * ux
            pts[:, 1] = by_v + r_hits * uy
            lines_out.append(fit_fn(pts, huber, 0, 0.01, 0.01).ravel().tolist())

        return (lines_out[0], lines_out[1], lines_out[2], lines_out[3])

    @staticmethod
    def _extract_oriented_corner_patches_into(
        p_norm: np.ndarray, local_corners: Tuple[Tuple[float, float], ...],
        pcx: float, pcy: float, pr: int, offset_dist: float, dst_slot: np.ndarray
    ) -> bool:
        ph, pw = p_norm.shape
        c0, c1, c2, c3 = local_corners
        for idx_k, (px, py) in enumerate((c0, c1, c3, c2)):
            vx, vy = px - pcx, py - pcy
            nrm = math.hypot(vx, vy)
            if nrm < 1e-3:
                return False
            s_dir = offset_dist / nrm
            zx, zy = int(round(px + vx * s_dir)), int(round(py + vy * s_dir))
            if zx - pr < 0 or zy - pr < 0 or zx + pr > pw or zy + pr > ph:
                return False
            sub = p_norm[zy - pr:zy + pr, zx - pr:zx + pr]
            if idx_k == 1: sub = sub[:, ::-1]
            elif idx_k == 2: sub = sub[::-1, :]
            elif idx_k == 3: sub = sub[::-1, ::-1]
            dst_slot[idx_k] = sub
        return True

    @staticmethod
    def _score_4_patches_median(stack4: np.ndarray) -> Tuple[int, float]:
        s0, s1, s2, s3 = stack4[0], stack4[1], stack4[2], stack4[3]
        sum_all = s0 + s1 + s2 + s3
        diffs = [0.0, 0.0, 0.0, 0.0]
        for k, (a, b, c) in enumerate(((s1, s2, s3), (s0, s2, s3), (s0, s1, s3), (s0, s1, s2))):
            mn = np.minimum(np.minimum(a, b), c)
            mx = np.maximum(np.maximum(a, b), c)
            med = (sum_all - stack4[k]) - mn - mx
            diffs[k] = float(np.mean(np.abs(stack4[k] - med)))
        best_idx, best_v, second_v = 0, diffs[0], -1.0
        for k in range(1, 4):
            v = diffs[k]
            if v > best_v:
                second_v, best_v, best_idx = best_v, v, k
            elif v > second_v:
                second_v = v
        return best_idx, best_v / (second_v + 1e-5)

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
        cfg = self.cfg
        H, W = full_gray.shape
        inv_scale = 1.0 / scale
        s_chip = med_size * inv_scale
        half_p = int(max(min(sh, sv) * inv_scale * 0.62, s_chip * 0.95))
        patch_side = 2 * half_p
        half_chip = s_chip * 0.5
        span = int(half_chip * 0.72)
        r_start, r_end = max(2, int(half_chip * 0.45)), int(half_chip * 1.40)
        can_trace = (r_end - r_start >= 5)
        eff_ray_step = (cfg.ray_step if s_chip <= 90.0 else max(cfg.ray_step, int(round(s_chip / 28.0)))) if HAS_NUMBA else cfg.ray_step
        s_vals = np.arange(-span, span + 1, eff_ray_step, dtype=np.float32) if can_trace else np.empty(0, dtype=np.float32)
        r_vals = np.arange(r_start, r_end, dtype=np.float32) if can_trace else np.empty(0, dtype=np.float32)
        r_mid_vals = (r_vals + 0.5) if can_trace else np.empty(0, dtype=np.float32)
        if s_vals.size < 4:
            can_trace = False

        rad = math.radians(ang)
        vhx, vhy = float(math.cos(rad)), float(math.sin(rad))
        vvx, vvy = -vhy, vhx
        illum_k = max(5, int(round(s_chip * 0.70)) | 1)
        half_illum = illum_k >> 1
        pr = max(3, int(cfg.corner_patch_ratio * s_chip))
        offset_dist = pr * cfg.corner_offset_ratio
        max_dev_sq = (s_chip * 0.25) ** 2
        soft_outlier_px = cfg.soft_outlier_px
        dx_h, dy_h, dx_v, dy_v = half_chip * vhx, half_chip * vhy, half_chip * vvx, half_chip * vvy
        sampled_verified = self._select_uniform_sample(verified_keys)

        geom4 = scratch4 = None
        if can_trace:
            S, R = int(s_vals.size), int(r_vals.size)
            dirs = ((-vvx, -vvy, vhx, vhy), (vvx, vvy, vhx, vhy), (-vhx, -vhy, vvx, vvy), (vhx, vhy, vvx, vvy))
            if HAS_NUMBA:
                u_arr = np.array([(ux, uy) for ux, uy, _, _ in dirs], dtype=np.float32)
                tan_arr = np.array([(tx, ty) for _, _, tx, ty in dirs], dtype=np.float32)
                geom4 = (u_arr, tan_arr, s_vals, r_vals)
                scratch4 = (
                    np.empty((4, S, 2), np.float32),
                    np.empty(S, np.float32),
                    np.empty(S, np.float32),
                    np.empty(S, np.float32),
                    np.empty(4, np.intp),
                )
            else:
                ray_geom_list: List[tuple] = []
                for ux, uy, tx, ty in dirs:
                    tan_x = (s_vals * tx)[:, None]
                    tan_y = (s_vals * ty)[:, None]
                    ray_x = (r_vals * ux)[None, :]
                    ray_y = (r_vals * uy)[None, :]
                    ray_geom_list.append((
                        ux, uy, tan_x, tan_y, ray_x, ray_y,
                        float(ray_x[0, 0]), float(ray_x[0, -1]),
                        float(ray_y[0, 0]), float(ray_y[0, -1]),
                    ))
                geom4 = tuple(ray_geom_list)
                scratch4 = (
                    np.empty((S, R), np.float32), np.empty((S, R), np.float32),
                    np.empty((S, R), np.intp),
                    np.empty((S, R - 1), np.float32),
                    np.empty((S, R - 1), np.bool_), np.empty((S, R - 1), np.bool_),
                    np.empty((S, 2), np.float32),
                    np.arange(S, dtype=np.intp),
                )

        patch_u8 = np.empty((patch_side, patch_side), dtype=np.uint8)
        patch_f = np.empty((patch_side, patch_side), dtype=np.float32)
        patch_flat = patch_f.ravel()
        p_norm = np.empty((patch_side, patch_side), dtype=np.float32)

        d_patch = 2 * pr
        n_pix = d_patch * d_patch
        n_cand = len(sampled_verified)
        stacks_buf = np.empty((n_cand, 4, d_patch, d_patch), dtype=np.float32)
        std_tmp_2d = np.empty((4, n_pix), dtype=np.float32)
        corners_arr = np.empty((4, 2), dtype=np.float32)

        n_stacks = 0
        debug_chips: List[ChipDebugInfo] = []
        flat_chips_res_idx: List[int] = []
        lim_w, lim_h = W - half_p, H - half_p

        iter_items = nodes.items() if collect_debug else ((k, nodes[k]) for k in sampled_verified)
        for (gi, gj), (sx, sy) in iter_items:
            cx, cy = sx * inv_scale, sy * inv_scale
            ix, iy = int(round(cx)), int(round(cy))
            if ix < half_p or iy < half_p or ix >= lim_w or iy >= lim_h:
                continue
            ox_i, oy_i = ix - half_p, iy - half_p
            pcx, pcy = float(cx - ox_i), float(cy - oy_i)
            ideal = (
                (pcx - dx_h - dx_v, pcy - dy_h - dy_v), (pcx + dx_h - dx_v, pcy + dy_h - dy_v),
                (pcx + dx_h + dx_v, pcy + dy_h + dy_v), (pcx - dx_h + dx_v, pcy - dy_h + dy_v),
            )
            if collect_debug and (gi, gj) not in sampled_verified:
                ox_p, oy_p = float(ox_i), float(oy_i)
                debug_chips.append(ChipDebugInfo(gi, gj, (cx, cy), [(ox_p + lx, oy_p + ly) for (lx, ly) in ideal], -1, 0.0))
                continue
            cv2.GaussianBlur(full_gray[oy_i:iy + half_p, ox_i:ix + half_p], (3, 3), 0, dst=patch_u8)
            np.copyto(patch_f, patch_u8)
            if not can_trace:
                local_corners = ideal
            else:
                edges4 = self._find_4_outward_edges(patch_f, patch_flat, pcx, pcy, geom4, r_mid_vals, soft_outlier_px, scratch4)
                if edges4 is None:
                    local_corners = ideal
                else:
                    cand = self._intersect_4_edges(*edges4)
                    local_corners = tuple(
                        c if ((c[0] - id_p[0]) ** 2 + (c[1] - id_p[1]) ** 2) <= max_dev_sq else id_p
                        for c, id_p in zip(cand, ideal)
                    )

            slot = stacks_buf[n_stacks]
            if HAS_NUMBA:
                corners_arr[0, 0], corners_arr[0, 1] = local_corners[0]
                corners_arr[1, 0], corners_arr[1, 1] = local_corners[1]
                corners_arr[2, 0], corners_arr[2, 1] = local_corners[2]
                corners_arr[3, 0], corners_arr[3, 1] = local_corners[3]
                isum_p = cv2.integral(patch_f)
                extracted = _extract_norm_corners_integral_njit(
                    patch_f, isum_p, corners_arr, pcx, pcy, pr, offset_dist, half_illum, slot
                )
            else:
                cv2.boxFilter(patch_f, -1, (illum_k, illum_k), dst=p_norm, normalize=True)
                np.subtract(patch_f, p_norm, out=p_norm)
                extracted = self._extract_oriented_corner_patches_into(
                    p_norm, local_corners, pcx, pcy, pr, offset_dist, slot
                )
                if extracted:
                    slot_2d = slot.reshape(4, n_pix)
                    means = slot_2d.mean(axis=1, keepdims=True)
                    np.subtract(slot_2d, means, out=std_tmp_2d)
                    np.multiply(std_tmp_2d, std_tmp_2d, out=std_tmp_2d)
                    stds = (np.sqrt(std_tmp_2d.mean(axis=1)) + 5.0)[:, None, None]
                    np.divide(slot, stds, out=slot)

            if extracted:
                n_stacks += 1
                if collect_debug:
                    flat_chips_res_idx.append(len(debug_chips))
            if collect_debug:
                ox_p, oy_p = float(ox_i), float(oy_i)
                debug_chips.append(ChipDebugInfo(gi, gj, (cx, cy), [(ox_p + lx, oy_p + ly) for (lx, ly) in local_corners], -1, 0.0))
        if n_stacks < 3:
            return -1, [0, 0, 0, 0], 0.0, debug_chips

        valid_stacks = stacks_buf[:n_stacks]
        mid_idx = n_stacks >> 1
        if n_stacks & 1:
            plate_corners = np.partition(valid_stacks, mid_idx, axis=0)[mid_idx]
        else:
            part_st = np.partition(valid_stacks, (mid_idx - 1, mid_idx), axis=0)
            plate_corners = 0.5 * (part_st[mid_idx - 1] + part_st[mid_idx])

        global_vote = self._score_4_patches_median(plate_corners)
        winner_idx = global_vote[0] if global_vote[1] > cfg.global_vote_min_score else -1
        if not collect_debug:
            return winner_idx, [0, 0, 0, 0], 0.0, debug_chips
        chip_votes = [0, 0, 0, 0]
        if n_stacks > 0:
            g_key_idx = global_vote[0]
            other_idxs = [m for m in range(4) if m != g_key_idx]
            master_key_v = plate_corners[g_key_idx].ravel()[None, None, :]
            master_reg_v = np.mean(plate_corners[other_idxs].reshape(3, -1), axis=0)[None, None, :]
            all_chips_arr = valid_stacks.reshape(n_stacks, 4, n_pix)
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
