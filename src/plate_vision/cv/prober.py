from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from ..interfaces import ProbeFn, ProberFactory
from ..types import BBoxXYWH, DetectorConfig, FOUR_PI, GridKey, LatticeBasis, Point2D


def build_median_chip_template(
    small_gray: np.ndarray,
    norm_roi: np.ndarray,
    roi_box: BBoxXYWH,
    nodes: Dict[GridKey, Point2D],
    med_size: float,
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
        if x1 >= rx and y1 >= ry and x2 <= rx2 and y2 <= ry2:
            crops_buf[cnt] = norm_roi[y1 - ry:y2 - ry, x1 - rx:x2 - rx]
        else:
            crops_buf[cnt] = small_gray[y1:y2, x1:x2]
        cnt += 1

    if cnt < 3:
        return None
    sub_crops = crops_buf[:cnt]
    mid = cnt >> 1
    if cnt & 1:
        return np.partition(sub_crops, mid, axis=0)[mid]
    p = np.partition(sub_crops, (mid - 1, mid), axis=0)
    return ((p[mid - 1].astype(np.uint16) + p[mid].astype(np.uint16)) >> 1).astype(np.uint8)


def probe_local_chip(
    small_gray: np.ndarray,
    norm_roi: np.ndarray,
    rx: int, ry: int, rx2: int, ry2: int,
    w: int, h: int,
    px: int, py: int, r: int,
    min_a: float, max_a: float, max_r_sq: float,
    chip_tmpl: Optional[np.ndarray],
    is_inner: bool,
    soft_inner_probe: bool,
) -> Optional[Point2D]:
    x1 = px - r if px > r else 0
    y1 = py - r if py > r else 0
    x2, y2 = min(w, px + r), min(h, py + r)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None

    if x1 >= rx and y1 >= ry and x2 <= rx2 and y2 <= ry2:
        roi = norm_roi[y1 - ry:y2 - ry, x1 - rx:x2 - rx]
    else:
        roi = small_gray[y1:y2, x1:x2]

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
        _, max_val, _, max_loc = cv2.minMaxLoc(
            cv2.matchTemplate(roi, chip_tmpl, cv2.TM_CCOEFF_NORMED)
        )
        if max_val > (0.48 if soft else 0.62):
            cx = float(x1 + max_loc[0] + chip_tmpl.shape[1] * 0.5)
            cy = float(y1 + max_loc[1] + chip_tmpl.shape[0] * 0.5)
            if (cx - px) ** 2 + (cy - py) ** 2 < max_r_sq:
                return (cx, cy)

    return None


def make_local_prober_factory(
    small_gray: np.ndarray,
    norm_roi: np.ndarray,
    roi_box: BBoxXYWH,
    cfg: DetectorConfig,
) -> ProberFactory:
    """Создаёт фабрику кэширующего пробера для передачи в math.lattice.build_and_expand_grid."""
    rx, ry, rw, rh = roi_box
    rx2, ry2 = rx + rw, ry + rh
    sg_h, sg_w = small_gray.shape

    def factory(nodes: Dict[GridKey, Point2D], basis: LatticeBasis, med_size: float) -> ProbeFn:
        is_list = [k[0] for k in nodes]
        js_list = [k[1] for k in nodes]
        init_cap = (max(is_list) - min(is_list) + 1) * (max(js_list) - min(js_list) + 1)
        need_tmpl = (len(nodes) < init_cap * 0.90) or cfg.soft_inner_probe
        chip_tmpl = (
            build_median_chip_template(small_gray, norm_roi, roi_box, nodes, med_size)
            if need_tmpl
            else None
        )

        r_probe = int(min(basis.sh, basis.sv) * 0.46)
        min_a, max_a = (0.55 * med_size) ** 2, (1.42 * med_size) ** 2
        max_r_sq = (r_probe * 0.60) ** 2
        cache: Dict[Tuple[int, int, bool], Optional[Point2D]] = {}

        def probe(px_f: float, py_f: float, inner: bool) -> Optional[Point2D]:
            key = (int(px_f), int(py_f), inner)
            if key not in cache:
                cache[key] = probe_local_chip(
                    small_gray, norm_roi,
                    rx, ry, rx2, ry2, sg_w, sg_h,
                    key[0], key[1], r_probe,
                    min_a, max_a, max_r_sq,
                    chip_tmpl, inner, cfg.soft_inner_probe,
                )
            return cache[key]

        return probe

    return factory