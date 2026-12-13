# pylint: disable=E0401
import os
import sys
import json
import time
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
import cv2
import numpy as np

CORNER_NAMES = ["ВЕРХНИЙ ЛЕВЫЙ", "ВЕРХНИЙ ПРАВЫЙ", "НИЖНИЙ ЛЕВЫЙ", "НИЖНИЙ ПРАВЫЙ"]
CORNER_CODES = ["TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"]

@dataclass
class Blob:
    """POD-структура первичного кандидата (аналог struct Blob в C++)."""
    cx: float
    cy: float
    size: float
    area: float

@dataclass
class ChipSample:
    """Данные анализа одного чипа для телеметрии и отрисовки."""
    cx_full: float
    cy_full: float
    box_full: np.ndarray
    win_corner_full: Tuple[float, float]
    winner_idx: int
    anomaly_ratio: float

@dataclass
class ProcessResult:
    """Структурированный результат обработки одного изображения."""
    success: bool
    image_path: str
    error_msg: str = ""
    winner_idx: int = -1
    votes: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    confidence: float = 0.0
    grid_shape: Tuple[int, int] = (0, 0)
    total_nodes: int = 0
    recovered_nodes: int = 0
    analyzed_keys: int = 0
    timings_ms: Dict[str, float] = field(default_factory=dict)
    render_data: Optional[Dict[str, Any]] = None

class DetectorConfig:
    """Полностью относительная конфигурация (не зависит от типа и размерности пластины)."""
    def __init__(self):
        self.enable_debug = False
        self.save_result_image = False
        self.result_path = "result_grid.jpg"

        # Масштаб рабочего кадра и относительные пороги сегментации
        self.working_max_side = 1024.0
        self.min_blob_area_ratio = 0.00008     # Доля от площади рабочего кадра (~80 px при 1024x768)
        self.min_compactness = 0.45
        self.otsu_dark_factors = (0.78, 0.92, 1.05, 1.15)  # Многоуровневый относительный порог Отсу
        self.min_bbox_fill_ratio = 0.45        # Минимальная плотность чипов внутри их охватывающего прямоугольника

        # Относительные параметры авто-масштаба и графа решётки
        self.size_tolerance = 0.45
        self.node_snap_ratio = 0.36
        self.max_grid_gap = 1
        self.line_fill_ratio = 0.50
        self.max_expand_steps = 16

        # Относительные параметры анализа ключей
        self.patch_to_chip_ratio = 1.95
        self.corner_patch_ratio = 0.20
        self.corner_offset_ratio = 0.65
        self.min_keys_to_analyze = 5
        self.pct_keys_to_analyze = 0.35

        # Относительные пороги контроля качества датасета
        self.min_grid_fill_warning = 0.80
        self.min_confidence_thresh = 0.60
class GridDetector:
    def __init__(self, config: DetectorConfig, debug_dir: str = "debug_output"):
        self.cfg = config
        self.debug_dir = debug_dir
        if self.cfg.enable_debug:
            if os.path.exists(debug_dir):
                shutil.rmtree(debug_dir)
            os.makedirs(debug_dir)

    def save_dbg(self, name: str, img: np.ndarray) -> None:
        if self.cfg.enable_debug:
            cv2.imwrite(os.path.join(self.debug_dir, f"{name}.jpg"), img)

    def _collect_blobs_from_mask(self, th: np.ndarray, min_area: float) -> Tuple[List[Blob], list]:
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs, good_cnts = [], []
        for c in cnts:
            a = cv2.contourArea(c)
            p = cv2.arcLength(c, True)
            if a > min_area and p > 0 and (4.0 * np.pi * a) / (p * p) > self.cfg.min_compactness:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    blobs.append(Blob(
                        cx=M["m10"] / M["m00"],
                        cy=M["m01"] / M["m00"],
                        size=float(np.sqrt(a)),
                        area=float(a)
                    ))
                    good_cnts.append(c)
        return blobs, good_cnts

    def _score_blob_set(self, blobs: List[Blob]) -> Tuple[int, float]:
        """Оценивает качество набора кандидатов: (число однородных по размеру чипов, плотность заполнения)."""
        if len(blobs) < 4:
            return len(blobs), 0.0
        sizes = np.array([b.size for b in blobs], dtype=np.float32)
        med_s = float(np.median(sizes))
        uniform = [
            b for b in blobs
            if (1.0 - self.cfg.size_tolerance) * med_s < b.size < (1.0 + self.cfg.size_tolerance) * med_s
        ]
        if len(uniform) < 4:
            return len(uniform), 0.0

        pts = np.array([[b.cx, b.cy] for b in uniform])
        span_x = max(med_s, float(pts[:, 0].max() - pts[:, 0].min()))
        span_y = max(med_s, float(pts[:, 1].max() - pts[:, 1].min()))
        est_cap = max(4.0, (span_x * span_y) / ((med_s * 1.65) ** 2))
        return len(uniform), len(uniform) / est_cap

    def extract_blobs(self, gray: np.ndarray) -> Tuple[List[Blob], np.ndarray, list]:
        """Адаптивное выделение чёрных корпусов с пирамидальным выравниванием фона."""
        h, w = gray.shape
        min_area = max(16.0, float(h * w) * self.cfg.min_blob_area_ratio)

        # 1. Грубая оценка масштаба корпуса
        _, t_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        t_cnts, _ = cv2.findContours(t_otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sz = [np.sqrt(cv2.contourArea(c)) for c in t_cnts if cv2.contourArea(c) > min_area]
        blob_scale = float(np.median(sz)) if sz else max(6.0, min(h, w) / 40.0)

        # 2. Пирамидальное медианное выравнивание фона (сохраняет яркость металлической пластины)
        d = max(2, int(blob_scale / 3.0))
        dn = cv2.resize(gray, (max(1, w // d), max(1, h // d)), interpolation=cv2.INTER_AREA)
        bg = cv2.resize(cv2.medianBlur(dn, 7), (w, h), interpolation=cv2.INTER_LINEAR)
        self.save_dbg("02_bg_pyr", bg)

        flat = cv2.divide(gray, bg, scale=255)
        blurred = cv2.medianBlur(flat, 5)
        self.save_dbg("03_flat_blurred", blurred)

        otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        best_blobs, best_th, best_cnts = [], None, []
        best_uniform_count = -1

        # 3. Перебираем относительные множители Отсу и берём лучший по числу однородных чипов
        for factor in self.cfg.otsu_dark_factors:
            _, th = cv2.threshold(blurred, otsu_val * factor, 255, cv2.THRESH_BINARY_INV)
            blobs, good_cnts = self._collect_blobs_from_mask(th, min_area)
            u_cnt, fill_ratio = self._score_blob_set(blobs)

            if u_cnt > best_uniform_count:
                best_uniform_count = u_cnt
                best_blobs, best_th, best_cnts = blobs, th, good_cnts

            # Если сразу получили плотную однородную решётку — выходим досрочно
            if u_cnt >= 6 and fill_ratio >= self.cfg.min_bbox_fill_ratio:
                break

        self.save_dbg("04_thresh", best_th)
        return best_blobs, best_th, best_cnts

    def estimate_grid_geometry(self, blobs: List[Blob]):
        """Вычисляет авто-масштаб S_chip, угол наклона и шаги решётки L_step."""
        sizes = np.array([b.size for b in blobs], dtype=np.float32)
        med_size = float(np.median(sizes))

        keep_idx = [
            i for i, s in enumerate(sizes)
            if (1.0 - self.cfg.size_tolerance) * med_size < s < (1.0 + self.cfg.size_tolerance) * med_size
        ]
        if len(keep_idx) < 4:
            raise ValueError("Недостаточно однородных корпусов (<4) для построения геометрии")

        P = np.array([[blobs[i].cx, blobs[i].cy] for i in keep_idx], dtype=np.float64)
        D = np.linalg.norm(P[:, None] - P[None, :], axis=2)
        np.fill_diagonal(D, np.inf)
        nn = D.argmin(axis=1)

        deltas = P[nn] - P
        angs = np.arctan2(deltas[:, 1], deltas[:, 0])
        angs_norm = ((np.degrees(angs) + 45.0) % 90.0) - 45.0
        ang = float(np.median(angs_norm))

        vh = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        vv_init = np.array([-vh[1], vh[0]])

        hs, vs, v_vecs = [], [], []
        for p in P:
            ph, pv = (P - p) @ vh, (P - p) @ vv_init
            ch = ph[(ph > 0) & (np.abs(pv) < 0.25 * ph)]
            cv_mask = (pv > 0) & (np.abs(ph) < 0.28 * pv)
            if ch.size:
                hs.append(ch.min())
            if np.any(cv_mask):
                cand_v = (P - p)[cv_mask]
                dists_v = pv[cv_mask]
                best_v = cand_v[np.argmin(dists_v)]
                vs.append(float(np.min(dists_v)))
                v_vecs.append(best_v / (np.linalg.norm(best_v) + 1e-6))

        # Уточняем реальный наклон вертикальных столбцов (учитывает 3D-скос перспективы камеры)
        if len(v_vecs) >= 3:
            vv = np.median(np.array(v_vecs), axis=0)
            vv = vv / (np.linalg.norm(vv) + 1e-6)
        else:
            vv = vv_init

        sh = float(np.median(hs)) if hs else med_size * 1.8
        sv = float(np.median(vs)) if vs else med_size * 1.8
        return sh, sv, ang, med_size, P, keep_idx

    def _extract_largest_cluster(self, raw_nodes: dict, O, sh, sv, vh, vv) -> dict:
        max_dist = min(sh, sv) * self.cfg.node_snap_ratio
        valid = {}
        for (i, j), pt in raw_nodes.items():
            ideal = O + i * sh * vh + j * sv * vv
            if np.linalg.norm(np.array(pt) - ideal) <= max_dist:
                valid[(i, j)] = pt

        if not valid:
            return {}

        max_step = self.cfg.max_grid_gap + 1
        unvisited = set(valid.keys())
        best_cluster = set()

        while unvisited:
            start = next(iter(unvisited))
            cluster = {start}
            queue = [start]
            unvisited.remove(start)

            while queue:
                ci, cj = queue.pop(0)
                neighbors = [
                    (ni, nj) for (ni, nj) in unvisited
                    if abs(ni - ci) <= max_step and abs(nj - cj) <= max_step
                ]
                for nb in neighbors:
                    unvisited.remove(nb)
                    cluster.add(nb)
                    queue.append(nb)

            if len(cluster) > len(best_cluster):
                best_cluster = cluster

        return {k: valid[k] for k in best_cluster}

    def _probe_local_chip(self, gray: np.ndarray, px: int, py: int, r: int, med_size: float):
        h, w = gray.shape
        x1, y1 = max(0, px - r), max(0, py - r)
        x2, y2 = min(w, px + r), min(h, py + r)
        roi = gray[y1:y2, x1:x2]
        if roi.shape[0] < max(6, int(med_size * 0.5)) or roi.shape[1] < max(6, int(med_size * 0.5)):
            return None

        if (float(np.max(roi)) - float(np.min(roi))) < 35.0:
            return None

        otsu_loc, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        for factor in (0.88, 1.02):
            _, lt = cv2.threshold(roi, otsu_loc * factor, 255, cv2.THRESH_BINARY_INV)
            lc, _ = cv2.findContours(lt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for c in lc:
                a = cv2.contourArea(c)
                per = cv2.arcLength(c, True)
                if per > 0 and 0.62 * med_size < np.sqrt(a) < 1.35 * med_size and (4.0 * np.pi * a) / (
                        per * per) > 0.50:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        cx = x1 + M["m10"] / M["m00"]
                        cy = y1 + M["m01"] / M["m00"]
                        if np.hypot(cx - px, cy - py) < r * 0.55:
                            return (cx, cy)
        return None

    def _predict_from_neighbor(self, i: int, j: int, nodes: dict, O, sh, sv, vh, vv) -> np.ndarray:
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nb = (i + di, j + dj)
            if nb in nodes:
                return np.array(nodes[nb]) - di * sh * vh - dj * sv * vv
        return O + i * sh * vh + j * sv * vv

    def build_lattice(self, P: np.ndarray, sh: float, sv: float, ang: float, gray: np.ndarray, med_size: float):
        vh = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        vv = np.array([-vh[1], vh[0]])
        uv = np.column_stack([P @ vh / sh, P @ vv / sv])
        ij = np.round(uv - np.median(uv % 1.0, axis=0)).astype(int)
        O = np.median(P - ij @ np.array([sh * vh, sv * vv]), axis=0)

        raw_nodes = {tuple(c): (float(p[0]), float(p[1])) for c, p in zip(ij, P)}
        nodes = self._extract_largest_cluster(raw_nodes, O, sh, sv, vh, vv)
        if not nodes:
            return {}, [], vh, vv, O, (0, 0)

        rec = []
        keys_arr = np.array(list(nodes.keys()))
        min_i, max_i = int(keys_arr[:, 0].min()), int(keys_arr[:, 0].max())
        min_j, max_j = int(keys_arr[:, 1].min()), int(keys_arr[:, 1].max())
        r = int(min(sh, sv) * 0.44)

        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                if (i, j) in nodes:
                    continue
                pred = self._predict_from_neighbor(i, j, nodes, O, sh, sv, vh, vv)
                pt = self._probe_local_chip(gray, int(pred[0]), int(pred[1]), r, med_size)
                if pt is not None:
                    nodes[(i, j)] = pt
                    rec.append(pt)

        for _ in range(self.cfg.max_expand_steps):
            expanded = False
            span_j = max_j - min_j + 1
            req_along_j = max(2, int(np.ceil(span_j * self.cfg.line_fill_ratio)))

            for cand_i, is_plus in [(max_i + 1, True), (min_i - 1, False)]:
                found_line = {}
                for j in range(min_j, max_j + 1):
                    pred = self._predict_from_neighbor(cand_i, j, nodes, O, sh, sv, vh, vv)
                    pt = self._probe_local_chip(gray, int(pred[0]), int(pred[1]), r, med_size)
                    if pt is not None:
                        found_line[(cand_i, j)] = pt
                if len(found_line) >= req_along_j:
                    nodes.update(found_line)
                    rec.extend(found_line.values())
                    if is_plus:
                        max_i = cand_i
                    else:
                        min_i = cand_i
                    expanded = True

            span_i = max_i - min_i + 1
            req_along_i = max(2, int(np.ceil(span_i * self.cfg.line_fill_ratio)))

            for cand_j, is_plus in [(max_j + 1, True), (min_j - 1, False)]:
                found_line = {}
                for i in range(min_i, max_i + 1):
                    pred = self._predict_from_neighbor(i, cand_j, nodes, O, sh, sv, vh, vv)
                    pt = self._probe_local_chip(gray, int(pred[0]), int(pred[1]), r, med_size)
                    if pt is not None:
                        found_line[(i, cand_j)] = pt
                if len(found_line) >= req_along_i:
                    nodes.update(found_line)
                    rec.extend(found_line.values())
                    if is_plus:
                        max_j = cand_j
                    else:
                        min_j = cand_j
                    expanded = True

            if not expanded:
                break

        grid_shape = (max_j - min_j + 1, max_i - min_i + 1)
        return nodes, rec, vh, vv, O, grid_shape
    def _extract_rotated_patch(self, full_gray: np.ndarray, cx: float, cy: float, ang: float, patch_size: int) -> Optional[np.ndarray]:
        h, w = full_gray.shape
        half = patch_size / 2.0
        if cx - half < 0 or cy - half < 0 or cx + half >= w or cy + half >= h:
            return None

        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        M[0, 2] += half - cx
        M[1, 2] += half - cy
        return cv2.warpAffine(full_gray, M, (patch_size, patch_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def analyze_keys(self, full_gray: np.ndarray, nodes: dict, scale: float, ang: float, sh: float, sv: float, med_size: float):
        """Симметричный анализ 4-х углов чипа с подавлением градиента освещения поперёк патча."""
        H, W = full_gray.shape
        s_chip = med_size / scale
        l_step = min(sh, sv) / scale

        patch_size = int(max(l_step * 1.15, s_chip * self.cfg.patch_to_chip_ratio))
        if patch_size < 16 or s_chip < 10.0:
            return [0, 0, 0, 0], []

        pts_full = sorted(
            [(p[0] / scale, p[1] / scale) for p in nodes.values()],
            key=lambda p: (p[0] - W / 2.0) ** 2 + (p[1] - H / 2.0) ** 2
        )
        target_count = min(len(pts_full), max(self.cfg.min_keys_to_analyze, int(np.ceil(len(pts_full) * self.cfg.pct_keys_to_analyze))))

        votes = [0, 0, 0, 0]
        samples: List[ChipSample] = []

        k1 = max(3, int(0.05 * s_chip) | 1)
        k2 = max(3, int(0.50 * s_chip) | 1)
        kernel1 = np.ones((k1, k1), np.uint8)
        kernel2 = np.ones((k2, k2), np.uint8)

        for idx, (cx, cy) in enumerate(pts_full):
            if len(samples) >= target_count:
                break

            patch = self._extract_rotated_patch(full_gray, cx, cy, ang, patch_size)
            if patch is None:
                continue

            g = cv2.GaussianBlur(patch, (3, 3), 0)
            ch, cw = g.shape
            m_y, m_x = int(ch * 0.15), int(cw * 0.15)
            base_otsu, _ = cv2.threshold(g[m_y:ch - m_y, m_x:cw - m_x], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            cc = np.array([cw / 2.0, ch / 2.0])

            rect = None
            for factor in (1.0, 0.85, 0.72):
                _, mask_try = cv2.threshold(g, base_otsu * factor, 255, cv2.THRESH_BINARY_INV)
                opened = cv2.morphologyEx(mask_try, cv2.MORPH_OPEN, kernel1)
                solid = cv2.morphologyEx(opened, cv2.MORPH_OPEN, kernel2)
                cnts, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in sorted(cnts, key=cv2.contourArea, reverse=True):
                    r = cv2.minAreaRect(c)
                    wr, hr = r[1]
                    if wr < 1 or hr < 1:
                        continue
                    if (max(wr, hr) / min(wr, hr) < 1.24 and cv2.contourArea(c) > 0.75 * wr * hr and
                            0.65 * s_chip < min(wr, hr) < 1.35 * s_chip and
                            np.linalg.norm(np.array(r[0]) - cc) < 0.20 * patch_size):
                        rect = r
                        break
                if rect is not None:
                    break

            if rect is None:
                self.save_dbg(f"S{idx}_reject", patch)
                continue

            box = cv2.boxPoints(rect)
            rc = np.array(rect[0])

            # Вычитаем низкочастотную карту освещения внутри патча (убивает перекос света слева-направо)
            g_float = g.astype(np.float32)
            small_p = cv2.resize(g_float, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            illum_small = cv2.GaussianBlur(small_p, (0, 0), sigmaX=max(1.5, s_chip * 0.35 * 0.25))
            illum_field = cv2.resize(illum_small, (cw, ch), interpolation=cv2.INTER_LINEAR)
            p_norm = g_float - illum_field

            ordered_corners = [None] * 4
            for pt in box:
                idx_c = (1 if pt[1] >= rc[1] else 0) * 2 + (1 if pt[0] >= rc[0] else 0)
                ordered_corners[idx_c] = pt

            if any(c is None for c in ordered_corners):
                continue

            patch_r = max(3, int(self.cfg.corner_patch_ratio * s_chip))
            corner_patches = []
            valid_corners = True

            for c_idx, pt in enumerate(ordered_corners):
                diag_vec = pt - rc
                diag_len = np.linalg.norm(diag_vec)
                if diag_len < 1e-3:
                    valid_corners = False
                    break
                u_diag = diag_vec / diag_len
                zc = pt + u_diag * (patch_r * self.cfg.corner_offset_ratio)
                zx, zy = int(round(zc[0])), int(round(zc[1]))

                if zx - patch_r < 0 or zy - patch_r < 0 or zx + patch_r > cw or zy + patch_r > ch:
                    valid_corners = False
                    break

                sub = p_norm[zy - patch_r:zy + patch_r, zx - patch_r:zx + patch_r]
                if c_idx == 1:
                    sub = cv2.flip(sub, 1)
                elif c_idx == 2:
                    sub = cv2.flip(sub, 0)
                elif c_idx == 3:
                    sub = cv2.flip(sub, -1)
                # Убираем локальный сдвиг яркости (блик/тень) на конкретном углу, оставляя только геометрию прорези
                sub = sub - float(np.mean(sub))
                corner_patches.append(sub)

            if not valid_corners:
                continue

            diffs = []
            for k in range(4):
                others = np.stack([corner_patches[m] for m in range(4) if m != k], axis=0)
                med_other = np.median(others, axis=0)
                diffs.append(float(np.mean(np.abs(corner_patches[k] - med_other))))

            win = int(np.argmax(diffs))
            sorted_d = sorted(diffs)
            anomaly_ratio = sorted_d[-1] / (sorted_d[-2] + 1e-5)
            votes[win] += 1

            box_local = box - np.array([patch_size / 2.0, patch_size / 2.0])
            rad_ang = np.radians(ang)
            R_inv = np.array([[np.cos(rad_ang), -np.sin(rad_ang)], [np.sin(rad_ang), np.cos(rad_ang)]])
            box_full = (box_local @ R_inv.T) + np.array([cx, cy])

            win_pt_local = ordered_corners[win] + (ordered_corners[win] - rc) * 0.35
            win_vec = (win_pt_local - np.array([patch_size / 2.0, patch_size / 2.0])) @ R_inv.T
            win_full = (cx + win_vec[0], cy + win_vec[1])

            samples.append(ChipSample(
                cx_full=cx, cy_full=cy,
                box_full=box_full,
                win_corner_full=win_full,
                winner_idx=win,
                anomaly_ratio=anomaly_ratio
            ))

            if self.cfg.enable_debug:
                vis_p = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
                cv2.polylines(vis_p, [box.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
                cv2.circle(vis_p, tuple(np.round(win_pt_local).astype(int)), 4, (0, 0, 255), -1)
                self.save_dbg(f"S{idx}_win{win}", vis_p)

        return votes, samples
    def _draw_corner_bracket(self, vis, O, sh, sv, vh, vv, ii, jj, winner_idx):
        if winner_idx < 0 or not ii or not jj:
            return
        corners_map = {
            0: (ii[0],  jj[0],   1,  1),
            1: (ii[-1], jj[0],  -1,  1),
            2: (ii[0],  jj[-1],  1, -1),
            3: (ii[-1], jj[-1], -1, -1),
        }
        ci, cj, di, dj = corners_map[winner_idx]
        vi, vj = ci - 0.75 * di, cj - 0.75 * dj
        arm = 1.4

        pt_corner = (O + vi * sh * vh + vj * sv * vv).astype(int)
        pt_arm1 = (O + (vi + di * arm) * sh * vh + vj * sv * vv).astype(int)
        pt_arm2 = (O + vi * sh * vh + (vj + dj * arm) * sv * vv).astype(int)

        cv2.line(vis, tuple(pt_corner), tuple(pt_arm1), (50, 255, 50), 4, cv2.LINE_AA)
        cv2.line(vis, tuple(pt_corner), tuple(pt_arm2), (50, 255, 50), 4, cv2.LINE_AA)

    def render_overlay(self, res: ProcessResult, expected_label: str = "") -> Optional[np.ndarray]:
        rd = res.render_data
        if not rd or "small_bgr" not in rd:
            return None

        vis = rd["small_bgr"].copy()
        scale = rd["scale"]
        med = rd["med"]

        cv2.drawContours(vis, rd["cnts_ok"], -1, (0, 0, 255), 2)
        for p in rd["rec"]:
            cv2.circle(vis, (int(p[0]), int(p[1])), int(med * 0.45), (255, 100, 0), 2)

        for s in rd["samples"]:
            box_s = (s.box_full * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [box_s], True, (0, 255, 255), 2)
            c_pt = (int(s.cx_full * scale), int(s.cy_full * scale))
            w_pt = (int(s.win_corner_full[0] * scale), int(s.win_corner_full[1] * scale))
            cv2.arrowedLine(vis, c_pt, w_pt, (0, 0, 255), 2, tipLength=0.35)

        nodes = rd["nodes"]
        if nodes:
            O, sh, sv, vh, vv = rd["O"], rd["sh"], rd["sv"], rd["vh"], rd["vv"]
            pos = lambda i, j: (O + i * sh * vh + j * sv * vv).astype(int)
            ii, jj = sorted({i for i, j in nodes}), sorted({j for i, j in nodes})
            for i in ii:
                cv2.line(vis, tuple(pos(i, jj[0] - 0.6)), tuple(pos(i, jj[-1] + 0.6)), (0, 220, 0), 1)
            for j in jj:
                cv2.line(vis, tuple(pos(ii[0] - 0.6, j)), tuple(pos(ii[-1] + 0.6, j)), (255, 160, 0), 1)
            self._draw_corner_bracket(vis, O, sh, sv, vh, vv, ii, jj, res.winner_idx)

        pred_code = CORNER_CODES[res.winner_idx] if res.winner_idx >= 0 else "NONE"
        expected_cap = res.grid_shape[0] * res.grid_shape[1]
        line1 = f"Pred: {pred_code} | Exp: {expected_label or 'N/A'} | Votes: {res.votes}"
        line2 = f"Grid: {res.grid_shape[0]}x{res.grid_shape[1]} | Nodes: {res.total_nodes}/{expected_cap} (Rec: {res.recovered_nodes}) | {res.error_msg}"
        cv2.rectangle(vis, (5, 5), (min(vis.shape[1] - 5, 780), 58), (0, 0, 0), -1)
        cv2.putText(vis, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        cv2.putText(vis, line2, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 220, 255), 1)
        return vis

    def process(self, path: str) -> ProcessResult:
        timings = {}
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        img = cv2.imread(path)
        if img is None:
            return ProcessResult(success=False, image_path=path, error_msg="Файл не найден")

        full_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h0, w0 = full_gray.shape
        scale = self.cfg.working_max_side / max(h0, w0)
        small_gray = cv2.resize(full_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small_bgr = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        timings["1_load_resize"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        blobs, th, good_cnts = self.extract_blobs(small_gray)
        timings["2_extract_blobs"] = (time.perf_counter() - t0) * 1000

        base_rd = {"small_bgr": small_bgr, "scale": scale, "med": 10.0, "cnts_ok": good_cnts, "rec": [], "samples": [], "nodes": {}}
        if len(blobs) < 4:
            timings["total"] = (time.perf_counter() - t_start) * 1000
            return ProcessResult(False, path, "Мало чипов (<4)", timings_ms=timings, render_data=base_rd)

        t0 = time.perf_counter()
        try:
            sh, sv, ang, med_size, P, keep_idx = self.estimate_grid_geometry(blobs)
            cnts_ok = [good_cnts[i] for i in keep_idx]
        except ValueError as e:
            timings["3_estimate_grid"] = (time.perf_counter() - t0) * 1000
            timings["total"] = (time.perf_counter() - t_start) * 1000
            return ProcessResult(False, path, str(e), timings_ms=timings, render_data=base_rd)
        timings["3_estimate_grid"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        nodes, rec, vh, vv, O, grid_shape = self.build_lattice(P, sh, sv, ang, small_gray, med_size)
        timings["4_build_lattice"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        votes, samples = self.analyze_keys(full_gray, nodes, scale, ang, sh, sv, med_size)
        timings["5_analyze_keys"] = (time.perf_counter() - t0) * 1000
        timings["total"] = (time.perf_counter() - t_start) * 1000

        total_votes = sum(votes)
        winner_idx = int(np.argmax(votes)) if total_votes > 0 else -1
        confidence = (votes[winner_idx] / total_votes) if total_votes > 0 else 0.0
        success = (len(nodes) >= 4) and (total_votes > 0)

        res = ProcessResult(
            success=success,
            image_path=path,
            error_msg="" if success else "Не распознаны углы чипов",
            winner_idx=winner_idx,
            votes=votes,
            confidence=confidence,
            grid_shape=grid_shape,
            total_nodes=len(nodes),
            recovered_nodes=len(rec),
            analyzed_keys=total_votes,
            timings_ms=timings,
            render_data={
                "small_bgr": small_bgr, "scale": scale, "med": med_size,
                "cnts_ok": cnts_ok, "rec": rec, "samples": samples,
                "nodes": nodes, "O": O, "sh": sh, "sv": sv, "vh": vh, "vv": vv
            }
        )

        if self.cfg.enable_debug or self.cfg.save_result_image:
            vis = self.render_overlay(res)
            if vis is not None:
                if self.cfg.enable_debug:
                    self.save_dbg("05_result_grid", vis)
                if self.cfg.save_result_image:
                    cv2.imwrite(self.cfg.result_path, vis)

        return res


def run_dataset_benchmark(group_folders: List[str], output_dir: str = "benchmark_report"):
    VALID_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    dir_wrong = os.path.join(output_dir, "1_wrong_or_failed")
    dir_low_conf = os.path.join(output_dir, "2_low_confidence")
    os.makedirs(dir_wrong)
    os.makedirs(dir_low_conf)

    cfg = DetectorConfig()
    cfg.enable_debug = False
    cfg.save_result_image = False
    detector = GridDetector(cfg)

    groups_files = {}
    total_images = 0
    for folder in group_folders:
        if not os.path.isdir(folder):
            print(f"[ПРЕДУПРЕЖДЕНИЕ] Папка не найдена: {folder}")
            groups_files[folder] = []
            continue
        files = sorted([
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith(VALID_EXT)
        ])
        groups_files[folder] = files
        total_images += len(files)

    if total_images == 0:
        print("[ОШИБКА] Изображения не найдены ни в одной из указанных папок.")
        return

    stage_keys = [
        "1_load_resize", "2_extract_blobs", "3_estimate_grid",
        "4_build_lattice", "5_analyze_keys", "total"
    ]
    timing_sums = {k: 0.0 for k in stage_keys}
    timing_counts = {k: 0 for k in stage_keys}

    processed_global = 0
    report_data = {
        "config": {
            "min_confidence_thresh": cfg.min_confidence_thresh,
            "min_grid_fill_warning": cfg.min_grid_fill_warning
        },
        "groups": {},
        "avg_timings_ms": {}
    }

    print(f"Запуск прогона датасета. Всего изображений: {total_images}\n")

    for folder in group_folders:
        files = groups_files[folder]
        if not files:
            continue

        group_name = os.path.basename(os.path.normpath(folder))
        results_in_group: List[ProcessResult] = []
        corner_histogram = [0, 0, 0, 0]

        for fpath in files:
            res = detector.process(fpath)
            results_in_group.append(res)
            if res.success and res.winner_idx >= 0:
                corner_histogram[res.winner_idx] += 1

            for k, val in res.timings_ms.items():
                if k in timing_sums:
                    timing_sums[k] += val
                    timing_counts[k] += 1

            processed_global += 1
            avg_tot = timing_sums["total"] / max(1, timing_counts["total"])
            avg_blobs = timing_sums["2_extract_blobs"] / max(1, timing_counts["2_extract_blobs"])
            avg_keys = timing_sums["5_analyze_keys"] / max(1, timing_counts["5_analyze_keys"])

            status_line = (
                f"\r[{processed_global}/{total_images}] Группа '{group_name}' | "
                f"Сред. время: {avg_tot:.1f} мс (Кляксы: {avg_blobs:.1f} мс, Ключи: {avg_keys:.1f} мс)"
            )
            sys.stdout.write(status_line)
            sys.stdout.flush()

        majority_idx = int(np.argmax(corner_histogram)) if sum(corner_histogram) > 0 else -1
        majority_name = CORNER_NAMES[majority_idx] if majority_idx >= 0 else "НЕ ОПРЕДЕЛЁН"

        ok_count = 0
        wrong_list = []
        low_conf_list = []
        low_nodes_list = []

        for res in results_in_group:
            fname = os.path.basename(res.image_path)
            save_name = f"{group_name}__{fname}"

            is_wrong = (not res.success) or (res.winner_idx != majority_idx)
            is_low_conf = (not is_wrong) and (res.confidence < cfg.min_confidence_thresh)

            grid_cap = max(1, res.grid_shape[0] * res.grid_shape[1])
            fill_ratio = res.total_nodes / grid_cap
            is_low_nodes = (res.total_nodes < 4) or (fill_ratio < cfg.min_grid_fill_warning)

            if is_wrong:
                wrong_list.append({
                    "file": fname,
                    "predicted_corner": CORNER_NAMES[res.winner_idx] if res.winner_idx >= 0 else "NONE",
                    "votes": res.votes,
                    "grid_shape": f"{res.grid_shape[0]}x{res.grid_shape[1]}",
                    "nodes_found": res.total_nodes,
                    "reason": res.error_msg if not res.success else "Неверный угол"
                })
                exp_code = CORNER_CODES[majority_idx] if majority_idx >= 0 else "UNKNOWN"
                vis = detector.render_overlay(res, expected_label=exp_code)
                if vis is not None:
                    cv2.imwrite(os.path.join(dir_wrong, save_name), vis)
            else:
                ok_count += 1
                if is_low_conf:
                    low_conf_list.append({
                        "file": fname,
                        "confidence_pct": round(res.confidence * 100, 1),
                        "votes": res.votes,
                        "analyzed_keys": res.analyzed_keys
                    })
                    exp_code = CORNER_CODES[majority_idx] if majority_idx >= 0 else "UNKNOWN"
                    vis = detector.render_overlay(res, expected_label=exp_code)
                    if vis is not None:
                        cv2.imwrite(os.path.join(dir_low_conf, save_name), vis)

            if is_low_nodes:
                low_nodes_list.append({
                    "file": fname,
                    "grid_shape": f"{res.grid_shape[0]}x{res.grid_shape[1]}",
                    "nodes_found": res.total_nodes,
                    "recovered_nodes": res.recovered_nodes
                })

        total_in_group = len(files)
        success_rate = round((ok_count / total_in_group) * 100, 2) if total_in_group else 0.0

        report_data["groups"][group_name] = {
            "folder_path": folder,
            "detected_majority_corner": majority_name,
            "majority_corner_code": CORNER_CODES[majority_idx] if majority_idx >= 0 else "UNKNOWN",
            "total_images": total_in_group,
            "successful_count": ok_count,
            "failed_or_wrong_count": len(wrong_list),
            "success_rate_pct": success_rate,
            "low_confidence_count": len(low_conf_list),
            "low_nodes_count": len(low_nodes_list),
            "wrong_images_details": wrong_list,
            "low_confidence_details": low_conf_list,
            "low_nodes_details": low_nodes_list
        }

    for k in stage_keys:
        report_data["avg_timings_ms"][k] = round(timing_sums[k] / max(1, timing_counts[k]), 2)

    json_path = os.path.join(output_dir, "report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    print("\n\n" + "=" * 65)
    print("ИТОГОВАЯ СВОДКА ПО ДАТАСЕТУ")
    print("=" * 65)
    for g_name, g_stat in report_data["groups"].items():
        print(f"Группа '{g_name}' -> Эталон: {g_stat['detected_majority_corner']}")
        print(f"  Успешно: {g_stat['successful_count']}/{g_stat['total_images']} ({g_stat['success_rate_pct']}%) | "
              f"Ошибок: {g_stat['failed_or_wrong_count']} | "
              f"Неуверенных (<{int(cfg.min_confidence_thresh*100)}%): {g_stat['low_confidence_count']} | "
              f"Неполная сетка (<{int(cfg.min_grid_fill_warning*100)}%): {g_stat['low_nodes_count']}")

    print("-" * 65)
    print("СРЕДНЕЕ ВРЕМЯ ВЫПОЛНЕНИЯ ПО ЭТАПАМ:")
    for k, v in report_data["avg_timings_ms"].items():
        print(f"  {k:<18}: {v:>6.2f} мс")
    print("=" * 65)
    print(f"Полный JSON-отчёт и проблемные кадры сохранены в: {os.path.abspath(output_dir)}")


def run_single_image(image_path: str, enable_debug: bool = True):
    cfg = DetectorConfig()
    cfg.enable_debug = enable_debug
    cfg.save_result_image = True
    cfg.result_path = "result_grid.jpg"

    detector = GridDetector(cfg)
    res = detector.process(image_path)

    if res.success:
        print(f"[УСПЕХ] Угол: {CORNER_NAMES[res.winner_idx]} | Уверенность: {res.confidence*100:.1f}% | Голоса: {res.votes}")
        print(f"Сетка: {res.grid_shape[0]}x{res.grid_shape[1]} | Узлов: {res.total_nodes} (достроено: {res.recovered_nodes}) | Время: {res.timings_ms.get('total', 0):.1f} мс")
    else:
        print(f"[ОШИБКА] {res.error_msg}")


if __name__ == "__main__":
    MODE = "dataset"

    if MODE == "single":
        run_single_image("photo.jpg", enable_debug=True)
    else:
        DATASET_FOLDERS = [
            "dataset/OK",
            "dataset/NOK_flip_180",
            "dataset/NOK_flip",
            "dataset/NOK_180",
        ]
        run_dataset_benchmark(DATASET_FOLDERS, output_dir="benchmark_report")
