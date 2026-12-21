import math
import cv2
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    njit = None
    HAS_NUMBA = False

_WARMED_UP = False

if HAS_NUMBA:
    @njit(nogil=True, cache=True)
    def trace_4_edges_njit(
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
                if (
                    p0x < 0 or p1x < 0 or p0x >= w or p1x >= w
                    or p0y < 0 or p1y < 0 or p0y >= h or p1y >= h
                ):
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
                            v_m2 = float(
                                patch_f[int(round(by + rv_m2 * uy)), int(round(bx + rv_m2 * ux))]
                            )
                            g_m1 = v_prev - v_m2
                        if ri + 1 < R:
                            rv_p1 = float(r_vals[ri + 1])
                            v_p1 = float(
                                patch_f[int(round(by + rv_p1 * uy)), int(round(bx + rv_p1 * ux))]
                            )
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
    def fuse_3_zscores_u8_njit(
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
    def extract_norm_corners_integral_njit(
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
else:
    trace_4_edges_njit = None
    fuse_3_zscores_u8_njit = None
    extract_norm_corners_integral_njit = None


def warmup_numba_kernels() -> None:
    """Единоразовый прогрев JIT-ядер на фиктивных массивах."""
    global _WARMED_UP
    if not HAS_NUMBA or _WARMED_UP:
        return

    w_patch = np.zeros((16, 16), dtype=np.float32)
    w_u = np.array([[0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    w_t = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    w_s = np.arange(-2, 3, dtype=np.float32)
    w_r = np.arange(2, 6, dtype=np.float32)
    trace_4_edges_njit(
        w_patch, 8.0, 8.0, w_u, w_t, w_s, w_r, 0.0,
        np.empty((4, 5, 2), np.float32),
        np.empty(5, np.float32),
        np.empty(5, np.float32),
        np.empty(5, np.float32),
        np.empty(4, np.intp),
    )

    w_z = np.zeros((8, 8), dtype=np.float32)
    fuse_3_zscores_u8_njit(w_z, w_z, w_z, w_z, w_z, w_z, w_z, np.empty((8, 8), dtype=np.uint8))

    w_isum4 = cv2.integral(w_patch)
    w_cxy = np.array([[4.0, 4.0], [12.0, 4.0], [12.0, 12.0], [4.0, 12.0]], dtype=np.float32)
    extract_norm_corners_integral_njit(
        w_patch, w_isum4, w_cxy, 8.0, 8.0, 2, 1.0, 2, np.empty((4, 4, 4), np.float32)
    )
    _WARMED_UP = True