from typing import List, Optional, Tuple
import cv2
import numpy as np
from ..math.geometry import compute_aligned_crop_quad
from ..types import BBoxXYWH, ChipCrop, GridResult


def extract_crops_from_grid(
    full_gray: np.ndarray,
    norm_roi: np.ndarray,
    roi_box: BBoxXYWH,
    grid: GridResult,
    scale: float,
    source: str = "original",
    pad_ratio: float = 0.25,
    align: bool = False,
    output_size: Optional[Tuple[int, int]] = None,
    only_verified: bool = True,
) -> List[ChipCrop]:
    """Вырезает патчи отдельных чипов по уже найденной сетке."""
    rx, ry, _, _ = roi_box
    target_keys = grid.verified_keys if only_verified else grid.nodes.keys()

    if source == "filtered":
        src_img = norm_roi
        H, W = src_img.shape
        coord_scale = 1.0
        ox_shift, oy_shift = float(rx), float(ry)
        chip_size = grid.med_size
    else:
        src_img = full_gray
        H, W = src_img.shape
        coord_scale = 1.0 / scale
        ox_shift, oy_shift = 0.0, 0.0
        chip_size = grid.med_size * coord_scale

    half_side = chip_size * (0.5 + pad_ratio)
    dst_pts = None
    out_w = out_h = 0
    if align:
        out_w, out_h = output_size or (
            max(16, int(round(2.0 * half_side))),
            max(16, int(round(2.0 * half_side))),
        )
        dst_pts = np.array(
            [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
            dtype=np.float32,
        )

    crops: List[ChipCrop] = []
    for gi, gj in sorted(target_keys):
        sx, sy = grid.nodes[(gi, gj)]
        cx = sx * coord_scale - ox_shift
        cy = sy * coord_scale - oy_shift

        if align and dst_pts is not None:
            src_pts = compute_aligned_crop_quad(cx, cy, half_side, grid.angle_deg)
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

        crops.append(
            ChipCrop(grid_i=gi, grid_j=gj, center=(cx, cy), bbox=(x1, y1, x2, y2), patch=patch)
        )

    return crops