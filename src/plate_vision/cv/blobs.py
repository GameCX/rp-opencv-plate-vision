from typing import List, Tuple
import math
import cv2
import numpy as np
from ..types import BlobCandidate, DetectorConfig, FOUR_PI
from .kernels import HAS_NUMBA, fuse_3_zscores_u8_njit, warmup_numba_kernels
from .preprocess import BufferPool


class ChipBlobExtractor:
    """Шаг 2: нормализация освещённости (Z-score) и поиск кандидатов-чипов."""

    def __init__(self, cfg: DetectorConfig, buffers: BufferPool) -> None:
        self.cfg = cfg
        self._buf = buffers
        warmup_numba_kernels()

    @staticmethod
    def _compute_zscore_box(
        gf: np.ndarray,
        gf_sq: np.ndarray,
        k: int,
        mean_buf: np.ndarray,
        sq_buf: np.ndarray,
        var_buf: np.ndarray,
        out_u8: np.ndarray,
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

    def build_norm_roi(self, gray_roi: np.ndarray) -> np.ndarray:
        h, w = gray_roi.shape
        gf = self._buf.get_2d("s2_gf", h, w, np.float32)
        np.copyto(gf, gray_roi)

        s_base = max(15, int((h if h <= w else w) * 0.14) | 1)
        sc0 = max(11, int(s_base * 0.60))
        sc1 = s_base
        sc2 = int(s_base * 1.75)

        acc_u8 = self._buf.get_2d("s2_acc_u8", h, w, np.uint8)
        norm_out = self._buf.get_2d("s2_norm_out", h, w, np.uint8)

        if HAS_NUMBA:
            k1 = sc0 | 1
            k2 = sc1 | 1
            k3 = max(15, sc2 | 1)
            m1 = self._buf.get_2d("s2_m1", h, w, np.float32)
            sq1 = self._buf.get_2d("s2_sq1", h, w, np.float32)
            m2 = self._buf.get_2d("s2_m2", h, w, np.float32)
            sq2 = self._buf.get_2d("s2_sq2", h, w, np.float32)
            m3 = self._buf.get_2d("s2_m3", h, w, np.float32)
            sq3 = self._buf.get_2d("s2_sq3", h, w, np.float32)

            cv2.boxFilter(gray_roi, cv2.CV_32F, (k1, k1), dst=m1, normalize=True)
            cv2.sqrBoxFilter(gray_roi, cv2.CV_32F, (k1, k1), dst=sq1, normalize=True)
            cv2.boxFilter(gray_roi, cv2.CV_32F, (k2, k2), dst=m2, normalize=True)
            cv2.sqrBoxFilter(gray_roi, cv2.CV_32F, (k2, k2), dst=sq2, normalize=True)
            cv2.boxFilter(gray_roi, cv2.CV_32F, (k3, k3), dst=m3, normalize=True)
            cv2.sqrBoxFilter(gray_roi, cv2.CV_32F, (k3, k3), dst=sq3, normalize=True)

            fuse_3_zscores_u8_njit(gf, m1, sq1, m2, sq2, m3, sq3, acc_u8)
        else:
            gf_sq = self._buf.get_2d("s2_gf_sq", h, w, np.float32)
            mean_buf = self._buf.get_2d("s2_mean", h, w, np.float32)
            sq_buf = self._buf.get_2d("s2_sq", h, w, np.float32)
            var_buf = self._buf.get_2d("s2_var", h, w, np.float32)
            tmp_u8 = self._buf.get_2d("s2_tmp_u8", h, w, np.uint8)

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
    ) -> Tuple[List[BlobCandidate], List[float]]:
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs: List[BlobCandidate] = []
        sizes: List[float] = []
        min_c = self.cfg.min_compactness
        max_c = self.cfg.max_compactness
        max_ar = self.cfg.max_aspect_ratio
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

    def extract(
        self, gray_roi: np.ndarray, offset_xy: Tuple[int, int]
    ) -> Tuple[List[BlobCandidate], float, np.ndarray]:
        h, w = gray_roi.shape
        ox, oy = offset_xy
        short_side = float(h if h <= w else w)
        min_s, max_s = max(5.0, short_side / 24.0), max(18.0, short_side / 1.6)
        min_area, max_area = min_s * min_s, max_s * max_s

        norm_roi = self.build_norm_roi(gray_roi)
        otsu_val, _ = cv2.threshold(norm_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        th_buf = self._buf.get_2d("s2_th", h, w, np.uint8)

        best_uniform: List[BlobCandidate] = []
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