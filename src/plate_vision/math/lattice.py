from collections import deque
from typing import Dict, List, Optional, Set, Tuple
import math
import numpy as np
from ..interfaces import ProberFactory
from ..types import BlobCandidate, DetectorConfig, GridKey, GridResult, LatticeBasis, Point2D


def estimate_grid_angle_deg(points: np.ndarray) -> float:
    """Циркулярная оценка угла ортогональной решётки по модулю 90° (диапазон [-45°, 45°])."""
    diff = points[None, :, :] - points[:, None, :]
    d2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
    np.fill_diagonal(d2, np.inf)
    deltas = points[np.argmin(d2, axis=1)] - points

    # Сворачиваем 90°-симметрию в 360° (4*theta), чтобы избежать разрыва на границе ±45°
    angles_4x = 4.0 * np.arctan2(deltas[:, 1], deltas[:, 0])
    med_sin = float(np.median(np.sin(angles_4x)))
    med_cos = float(np.median(np.cos(angles_4x)))
    return math.degrees(0.25 * math.atan2(med_sin, med_cos))


def fit_initial_basis(
    blobs: List[BlobCandidate],
    med_size: float,
) -> Tuple[LatticeBasis, Dict[GridKey, Point2D]]:
    """Оценивает базис (origin, sh, sv, угол) и привязывает блобы к целочисленным узлам (i, j)."""
    P = np.array([(b[0], b[1]) for b in blobs], dtype=np.float32)
    diff = P[None, :, :] - P[:, None, :]
    ang = estimate_grid_angle_deg(P)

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

    # uv = np.column_stack([P @ vh / sh, P @ vv / sv])
    # ij = np.round(uv - np.median(uv % 1.0, axis=0)).astype(int)
    uv = np.column_stack([P @ vh / sh, P @ vv / sv])
    # Циркулярная фаза по модулю 1.0 (устраняет разрыв 0.0 == 1.0)
    phase_ang = 2.0 * np.pi * uv
    phase = np.arctan2(
        np.median(np.sin(phase_ang), axis=0),
        np.median(np.cos(phase_ang), axis=0),
    ) / (2.0 * np.pi)
    ij = np.round(uv - (phase % 1.0)).astype(int)
    basis_mat = np.array([[sh * vhx, sh * vhy], [sv * vvx, sv * vvy]], dtype=np.float32)
    origin = np.median(P - ij @ basis_mat, axis=0)

    basis = LatticeBasis(
        ox=float(origin[0]),
        oy=float(origin[1]),
        angle_deg=ang,
        sh=sh,
        sv=sv,
        vhx=vhx,
        vhy=vhy,
        vvx=vvx,
        vvy=vvy,
    )
    raw_nodes = {(c[0], c[1]): (p[0], p[1]) for c, p in zip(ij.tolist(), P.tolist())}
    return basis, raw_nodes


def extract_largest_cluster(
    raw_nodes: Dict[GridKey, Point2D],
    basis: LatticeBasis,
    node_snap_ratio: float,
    max_grid_gap: int,
) -> Dict[GridKey, Point2D]:
    """Фильтрует узлы по отклонению от решётки и выделяет крупнейший связный кластер (BFS)."""
    max_d2 = (min(basis.sh, basis.sv) * node_snap_ratio) ** 2
    sh_vx, sh_vy = basis.sh * basis.vhx, basis.sh * basis.vhy
    sv_vx, sv_vy = basis.sv * basis.vvx, basis.sv * basis.vvy

    valid: Dict[GridKey, Point2D] = {}
    for (i, j), pt in raw_nodes.items():
        dx = pt[0] - (basis.ox + i * sh_vx + j * sv_vx)
        dy = pt[1] - (basis.oy + i * sh_vy + j * sv_vy)
        if dx * dx + dy * dy <= max_d2:
            valid[(i, j)] = pt

    if not valid:
        return {}

    step = max_grid_gap + 1
    offsets = [
        (di, dj)
        for di in range(-step, step + 1)
        for dj in range(-step, step + 1)
        if di or dj
    ]

    unvisited = set(valid.keys())
    best_cluster: Set[GridKey] = set()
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


def predict_node_xy(
    i: int,
    j: int,
    nodes: Dict[GridKey, Point2D],
    basis: LatticeBasis,
    perspective_pred: bool,
) -> Point2D:
    """Предсказывает координаты узла (i, j) по линейной экстраполяции соседей или базису."""
    sh_vx, sh_vy = basis.sh * basis.vhx, basis.sh * basis.vhy
    sv_vx, sv_vy = basis.sv * basis.vvx, basis.sv * basis.vvy

    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb1 = (i + di, j + dj)
        if nb1 in nodes:
            if perspective_pred and (i + 2 * di, j + 2 * dj) in nodes:
                x1, y1 = nodes[nb1]
                x2, y2 = nodes[(i + 2 * di, j + 2 * dj)]
                return (2.0 * x1 - x2, 2.0 * y1 - y2)
            nx, ny = nodes[nb1]
            return (nx - di * sh_vx - dj * sv_vx, ny - di * sh_vy - dj * sv_vy)

    return (basis.ox + i * sh_vx + j * sv_vx, basis.oy + i * sh_vy + j * sv_vy)


def build_and_expand_grid(
    blobs: List[BlobCandidate],
    med_size: float,
    cfg: DetectorConfig,
    prober_factory: Optional[ProberFactory] = None,
    raise_on_err: bool = False,
) -> Optional[GridResult]:
    """Полная реконструкция сетки: базис -> кластер -> добор внутренних и граничных узлов."""
    basis, raw_nodes = fit_initial_basis(blobs, med_size)
    nodes = extract_largest_cluster(raw_nodes, basis, cfg.node_snap_ratio, cfg.max_grid_gap)
    if len(nodes) < cfg.min_total_nodes:
        if raise_on_err:
            raise ValueError("Не удалось выделить связный кластер сетки")
        return None

    it_keys = iter(nodes.keys())
    min_i, min_j = next(it_keys)
    max_i, max_j = min_i, min_j
    for ki, kj in it_keys:
        if ki < min_i:
            min_i = ki
        elif ki > max_i:
            max_i = ki
        if kj < min_j:
            min_j = kj
        elif kj > max_j:
            max_j = kj

    verified_keys: Set[GridKey] = set(nodes.keys())
    probe = prober_factory(nodes, basis, med_size) if prober_factory is not None else None

    if probe is not None:
        # 1. Добор пропусков внутри начального прямоугольника
        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                if (i, j) not in nodes:
                    px, py = predict_node_xy(i, j, nodes, basis, cfg.perspective_pred)
                    pt = probe(px, py, True)
                    if pt is not None:
                        nodes[(i, j)] = pt
                        verified_keys.add((i, j))

        # 2. Итеративное расширение сетки по границам
        max_cols, fill_ratio = cfg.max_grid_cols, cfg.line_fill_ratio
        for _ in range(max_cols):
            expanded = False
            if max(max_i - min_i + 1, max_j - min_j + 1) >= max_cols:
                break

            req_j = max(2, int(math.ceil((max_j - min_j + 1) * fill_ratio)))
            for cand_i, is_plus in ((max_i + 1, True), (min_i - 1, False)):
                if (max_i - min_i + 2) > max_cols:
                    continue
                found: Dict[GridKey, Point2D] = {}
                for j in range(min_j, max_j + 1):
                    px, py = predict_node_xy(cand_i, j, nodes, basis, cfg.perspective_pred)
                    pt = probe(px, py, False)
                    if pt is not None:
                        found[(cand_i, j)] = pt
                if len(found) >= req_j:
                    nodes.update(found)
                    verified_keys.update(found.keys())
                    if is_plus:
                        max_i = cand_i
                    else:
                        min_i = cand_i
                    expanded = True

            req_i = max(2, int(math.ceil((max_i - min_i + 1) * fill_ratio)))
            for cand_j, is_plus in ((max_j + 1, True), (min_j - 1, False)):
                if (max_j - min_j + 2) > max_cols:
                    continue
                found = {}
                for i in range(min_i, max_i + 1):
                    px, py = predict_node_xy(i, cand_j, nodes, basis, cfg.perspective_pred)
                    pt = probe(px, py, False)
                    if pt is not None:
                        found[(i, cand_j)] = pt
                if len(found) >= req_i:
                    nodes.update(found)
                    verified_keys.update(found.keys())
                    if is_plus:
                        max_j = cand_j
                    else:
                        min_j = cand_j
                    expanded = True

            if not expanded:
                break

    # 3. Финальное заполнение оставшихся пустых ячеек (подтверждение или экстраполяция)
    for i in range(min_i, max_i + 1):
        for j in range(min_j, max_j + 1):
            if (i, j) not in nodes:
                px, py = predict_node_xy(i, j, nodes, basis, cfg.perspective_pred)
                pt = probe(px, py, True) if probe is not None else None
                if pt is not None:
                    nodes[(i, j)] = pt
                    verified_keys.add((i, j))
                else:
                    nodes[(i, j)] = (px, py)

    rows, cols = max_j - min_j + 1, max_i - min_i + 1
    min_rc = min(rows, cols)
    max_rc = max(rows, cols)
    if not (cfg.min_grid_rows <= min_rc <= cfg.max_grid_rows and cfg.min_grid_cols <= max_rc <= cfg.max_grid_cols):
        if raise_on_err:
            raise ValueError(f"Сетка {rows}x{cols} вне допустимого диапазона")
        return None

    return GridResult(
        nodes=nodes,
        verified_keys=verified_keys,
        angle_deg=basis.angle_deg,
        step_h=basis.sh,
        step_v=basis.sv,
        grid_shape=(rows, cols),
        detected_nodes=len(verified_keys),
        med_size=med_size,
    )


def select_uniform_sample(
    verified_keys: Set[GridKey],
    sample_ratio: float,
    min_sample_chips: int,
) -> Set[GridKey]:
    """Выбирает равномерную подвыборку подтверждённых чипов для ускоренного анализа ключей."""
    n_ver = len(verified_keys)
    target_n = min(n_ver, max(min_sample_chips, int(round(n_ver * sample_ratio))))
    if target_n >= n_ver:
        return verified_keys
    v_list = sorted(verified_keys)
    step_s = n_ver / float(target_n)
    return {v_list[int(i * step_s)] for i in range(target_n)}