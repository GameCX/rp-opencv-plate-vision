from typing import Dict, Tuple
import math
import cv2
import numpy as np
from ..types import BBoxXYWH, DetectorConfig
from .preprocess import FramePreprocessor


class PlateRoiSegmenter:
    """Шаг 1: быстрая сегментация ROI пластины на уменьшенном кадре."""

    def __init__(self, cfg: DetectorConfig, preprocessor: FramePreprocessor) -> None:
        self.cfg = cfg
        self._prep = preprocessor
        self._k3 = np.ones((3, 3), np.uint8)
        self._params_cache: Dict[Tuple[int, int], Tuple[Tuple[int, int], np.ndarray]] = {}

        max_tiny = max(256, int(math.ceil(cfg.working_max_side / 4.0)) + 4)
        self._tiny_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)
        self._grad_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)
        self._dens_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)
        self._mask_buf = np.empty((max_tiny, max_tiny), dtype=np.uint8)

    def segment(self, gray_small: np.ndarray) -> BBoxXYWH:
        h, w = gray_small.shape
        ds = 4
        hs, ws = max(16, h // ds), max(16, w // ds)

        if hs <= self._tiny_buf.shape[0] and ws <= self._tiny_buf.shape[1]:
            tiny = self._tiny_buf[:hs, :ws]
            grad = self._grad_buf[:hs, :ws]
            density = self._dens_buf[:hs, :ws]
            mask = self._mask_buf[:hs, :ws]
        else:
            tiny = np.empty((hs, ws), dtype=np.uint8)
            grad = np.empty((hs, ws), dtype=np.uint8)
            density = np.empty((hs, ws), dtype=np.uint8)
            mask = np.empty((hs, ws), dtype=np.uint8)

        cv2.resize(gray_small, (ws, hs), dst=tiny, interpolation=cv2.INTER_AREA)
        cv2.morphologyEx(tiny, cv2.MORPH_GRADIENT, self._k3, dst=grad)

        params = self._params_cache.get((hs, ws))
        if params is None:
            m_side = hs if hs <= ws else ws
            blur_k = max(5, int(m_side * 0.055) | 1)
            close_k = max(5, int(m_side * 0.04) | 1)
            params = ((blur_k, blur_k), self._prep.get_rect_kernel(close_k))
            self._params_cache[(hs, ws)] = params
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