from typing import List, Optional, Tuple
import math
import cv2
import numpy as np
from ..math.geometry import (
    compute_ideal_corners,
    filter_corners_by_deviation,
    intersect_4_edges,
)
from ..math.lattice import select_uniform_sample
from ..math.voting import (
    compute_median_corner_stack,
    score_4_patches_median,
    vote_individual_chips,
)
from ..types import ChipDebugInfo, DetectorConfig, GridResult, KeyAnalysisResult
from .kernels import (
    HAS_NUMBA,
    extract_norm_corners_integral_njit,
    trace_4_edges_njit,
    warmup_numba_kernels,
)


class OpenCvKeyAnalyzer:
    """Шаг 4 (OpenCV + Numba): субпиксельная трассировка углов и поиск ключа."""

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        warmup_numba_kernels()

    @staticmethod
    def _find_4_outward_edges(
        patch_f: np.ndarray,
        patch_flat: np.ndarray,
        pcx: float,
        pcy: float,
        geom4: tuple,
        r_mid_vals: np.ndarray,
        soft_outlier_px: float,
        scratch4: tuple,
    ) -> Optional[Tuple[List[float], List[float], List[float], List[float]]]:
        fit_fn, huber = cv2.fitLine, cv2.DIST_HUBER

        if HAS_NUMBA:
            u_arr, tan_arr, s_vals, r_vals = geom4
            pts_buf4, r_hits_buf, bx_buf, by_buf, counts_buf = scratch4
            ok = trace_4_edges_njit(
                patch_f, pcx, pcy, u_arr, tan_arr, s_vals, r_vals,
                soft_outlier_px, pts_buf4, r_hits_buf, bx_buf, by_buf, counts_buf,
            )
            if not ok:
                return None
            return (
                fit_fn(pts_buf4[0, :counts_buf[0]], huber, 0, 0.01, 0.01).ravel().tolist(),
                fit_fn(pts_buf4[1, :counts_buf[1]], huber, 0, 0.01, 0.01).ravel().tolist(),
                fit_fn(pts_buf4[2, :counts_buf[2]], huber, 0, 0.01, 0.01).ravel().tolist(),
                fit_fn(pts_buf4[3, :counts_buf[3]], huber, 0, 0.01, 0.01).ravel().tolist(),
            )

        # Fallback на чистый NumPy без Numba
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
            ray_ok = (
                (p0x >= 0) & (p1x >= 0) & (p0x < w) & (p1x < w)
                & (p0y >= 0) & (p1y >= 0) & (p0y < h) & (p1y < h)
            )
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
                sub = np.where(
                    safe,
                    np.clip(0.5 * (gm1 - gp1) / np.where(safe, denom, 1.0), -0.5, 0.5),
                    0.0,
                )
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
        p_norm: np.ndarray,
        local_corners: Tuple[Tuple[float, float], ...],
        pcx: float,
        pcy: float,
        pr: int,
        offset_dist: float,
        dst_slot: np.ndarray,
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
            if idx_k == 1:
                sub = sub[:, ::-1]
            elif idx_k == 2:
                sub = sub[::-1, :]
            elif idx_k == 3:
                sub = sub[::-1, ::-1]
            dst_slot[idx_k] = sub
        return True

    def analyze(
        self,
        full_gray: np.ndarray,
        grid: GridResult,
        scale: float,
        collect_debug: bool = False,
    ) -> KeyAnalysisResult:
        cfg = self.cfg
        H, W = full_gray.shape
        inv_scale = 1.0 / scale
        s_chip = grid.med_size * inv_scale
        half_p = int(max(min(grid.step_h, grid.step_v) * inv_scale * 0.62, s_chip * 0.95))
        patch_side = 2 * half_p
        half_chip = s_chip * 0.5

        span = int(half_chip * 0.72)
        r_start, r_end = max(2, int(half_chip * 0.45)), int(half_chip * 1.40)
        can_trace = (r_end - r_start) >= 5
        eff_ray_step = (
            cfg.ray_step if s_chip <= 90.0 else max(cfg.ray_step, int(round(s_chip / 28.0)))
        ) if HAS_NUMBA else cfg.ray_step

        s_vals = np.arange(-span, span + 1, eff_ray_step, dtype=np.float32) if can_trace else np.empty(0, dtype=np.float32)
        r_vals = np.arange(r_start, r_end, dtype=np.float32) if can_trace else np.empty(0, dtype=np.float32)
        r_mid_vals = (r_vals + 0.5) if can_trace else np.empty(0, dtype=np.float32)
        if s_vals.size < 4:
            can_trace = False

        rad = math.radians(grid.angle_deg)
        vhx, vhy = float(math.cos(rad)), float(math.sin(rad))
        vvx, vvy = -vhy, vhx
        illum_k = max(5, int(round(s_chip * 0.70)) | 1)
        half_illum = illum_k >> 1
        pr = max(3, int(cfg.corner_patch_ratio * s_chip))
        offset_dist = pr * cfg.corner_offset_ratio
        max_dev_sq = (s_chip * 0.25) ** 2
        dx_h, dy_h = half_chip * vhx, half_chip * vhy
        dx_v, dy_v = half_chip * vvx, half_chip * vvy

        sampled_verified = select_uniform_sample(
            grid.verified_keys, cfg.sample_ratio, cfg.min_sample_chips
        )

        geom4 = scratch4 = None
        if can_trace:
            S, R = int(s_vals.size), int(r_vals.size)
            dirs = (
                (-vvx, -vvy, vhx, vhy),
                (vvx, vvy, vhx, vhy),
                (-vhx, -vhy, vvx, vvy),
                (vhx, vhy, vvx, vvy),
            )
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
                    np.empty((S, R), np.float32),
                    np.empty((S, R), np.float32),
                    np.empty((S, R), np.intp),
                    np.empty((S, R - 1), np.float32),
                    np.empty((S, R - 1), np.bool_),
                    np.empty((S, R - 1), np.bool_),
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

        iter_items = grid.nodes.items() if collect_debug else ((k, grid.nodes[k]) for k in sampled_verified)
        for (gi, gj), (sx, sy) in iter_items:
            cx, cy = sx * inv_scale, sy * inv_scale
            ix, iy = int(round(cx)), int(round(cy))
            if ix < half_p or iy < half_p or ix >= lim_w or iy >= lim_h:
                continue

            ox_i, oy_i = ix - half_p, iy - half_p
            pcx, pcy = float(cx - ox_i), float(cy - oy_i)
            ideal = compute_ideal_corners(pcx, pcy, dx_h, dy_h, dx_v, dy_v)

            if collect_debug and (gi, gj) not in sampled_verified:
                ox_p, oy_p = float(ox_i), float(oy_i)
                debug_chips.append(
                    ChipDebugInfo(gi, gj, (cx, cy), [(ox_p + lx, oy_p + ly) for lx, ly in ideal], -1, 0.0)
                )
                continue

            cv2.GaussianBlur(full_gray[oy_i:iy + half_p, ox_i:ix + half_p], (3, 3), 0, dst=patch_u8)
            np.copyto(patch_f, patch_u8)

            if not can_trace:
                local_corners = ideal
            else:
                edges4 = self._find_4_outward_edges(
                    patch_f, patch_flat, pcx, pcy, geom4, r_mid_vals, cfg.soft_outlier_px, scratch4
                )
                if edges4 is None:
                    local_corners = ideal
                else:
                    cand = intersect_4_edges(*edges4)
                    local_corners = filter_corners_by_deviation(cand, ideal, max_dev_sq)

            slot = stacks_buf[n_stacks]
            if HAS_NUMBA:
                corners_arr[0, 0], corners_arr[0, 1] = local_corners[0]
                corners_arr[1, 0], corners_arr[1, 1] = local_corners[1]
                corners_arr[2, 0], corners_arr[2, 1] = local_corners[2]
                corners_arr[3, 0], corners_arr[3, 1] = local_corners[3]
                isum_p = cv2.integral(patch_f)
                extracted = extract_norm_corners_integral_njit(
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
                debug_chips.append(
                    ChipDebugInfo(
                        gi, gj, (cx, cy), [(ox_p + lx, oy_p + ly) for lx, ly in local_corners], -1, 0.0
                    )
                )

        if n_stacks < 3:
            return KeyAnalysisResult(winner_idx=-1, chips_debug=debug_chips)

        valid_stacks = stacks_buf[:n_stacks]
        plate_corners = compute_median_corner_stack(valid_stacks)
        global_vote = score_4_patches_median(plate_corners)
        winner_idx = global_vote[0] if global_vote[1] > cfg.global_vote_min_score else -1

        if not collect_debug:
            return KeyAnalysisResult(winner_idx=winner_idx, chips_debug=debug_chips)

        chip_votes, per_chip_hits = vote_individual_chips(valid_stacks, plate_corners, global_vote[0])
        for idx_item, bk, score in per_chip_hits:
            res_i = flat_chips_res_idx[idx_item]
            debug_chips[res_i].key_corner_idx = bk
            debug_chips[res_i].key_score = score

        if sum(chip_votes) == 0 and winner_idx >= 0:
            chip_votes[winner_idx] = 1
        if winner_idx < 0 and sum(chip_votes) > 0:
            winner_idx = int(np.argmax(chip_votes))

        tot_v = sum(chip_votes)
        confidence = (chip_votes[winner_idx] / tot_v) if (winner_idx >= 0 and tot_v > 0) else 0.0
        return KeyAnalysisResult(
            winner_idx=winner_idx,
            chip_votes=chip_votes,
            confidence=confidence,
            chips_debug=debug_chips,
        )