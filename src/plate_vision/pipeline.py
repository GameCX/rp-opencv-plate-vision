from typing import Dict, List, Optional, Tuple, Union
import time
import numpy as np
from .cv import (
    BufferPool,
    ChipBlobExtractor,
    FramePreprocessor,
    OpenCvKeyAnalyzer,
    PlateRoiSegmenter,
    extract_crops_from_grid,
    make_local_prober_factory,
)
from .interfaces import IKeyAnalyzer
from .math.lattice import build_and_expand_grid
from .types import (
    BBoxXYWH,
    CORNER_CODES,
    CORNER_NAMES,
    ChipCrop,
    DetectionReport,
    DetectorConfig,
)


class PlateOrientationPipeline:
    """Модульный детектор ориентации пластин (Шаги 1-3 OpenCV/Math + сменный Шаг 4)."""

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        key_analyzer: Optional[IKeyAnalyzer] = None,
    ) -> None:
        self.cfg = config or DetectorConfig()
        self._buffers = BufferPool()
        self._prep = FramePreprocessor(self.cfg)
        self._roi_seg = PlateRoiSegmenter(self.cfg, self._prep)
        self._blob_ext = ChipBlobExtractor(self.cfg, self._buffers)
        self._key_analyzer: IKeyAnalyzer = key_analyzer or OpenCvKeyAnalyzer(self.cfg)
        self._last_roi_box: Optional[BBoxXYWH] = None

    def reset_tracking(self) -> None:
        self._last_roi_box = None

    def detect_orientation(self, image: Union[np.ndarray, str]) -> int:
        full_gray = self._prep.prepare_gray(image)
        if full_gray is None:
            return -1
        small_gray, scale = self._prep.resize_working(full_gray)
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
            roi_box = self._roi_seg.segment(small_gray)

        rx, ry, rw, rh = roi_box
        blobs, med_size, norm_roi = self._blob_ext.extract(
            small_gray[ry:ry + rh, rx:rx + rw], (rx, ry)
        )

        # Откат на полный поиск, если трекинг потерял пластину
        if used_tracked and len(blobs) < self.cfg.min_total_nodes:
            self._last_roi_box = None
            roi_box = self._roi_seg.segment(small_gray)
            rx, ry, rw, rh = roi_box
            blobs, med_size, norm_roi = self._blob_ext.extract(
                small_gray[ry:ry + rh, rx:rx + rw], (rx, ry)
            )
            used_tracked = False

        if len(blobs) < self.cfg.min_total_nodes:
            self._last_roi_box = None
            return -1

        prober_factory = make_local_prober_factory(small_gray, norm_roi, roi_box, self.cfg)
        grid = build_and_expand_grid(blobs, med_size, self.cfg, prober_factory, raise_on_err=False)

        if grid is None and used_tracked:
            self._last_roi_box = None
            roi_box = self._roi_seg.segment(small_gray)
            rx, ry, rw, rh = roi_box
            blobs, med_size, norm_roi = self._blob_ext.extract(
                small_gray[ry:ry + rh, rx:rx + rw], (rx, ry)
            )
            if len(blobs) < self.cfg.min_total_nodes:
                return -1
            prober_factory = make_local_prober_factory(small_gray, norm_roi, roi_box, self.cfg)
            grid = build_and_expand_grid(blobs, med_size, self.cfg, prober_factory, raise_on_err=False)

        if grid is None:
            self._last_roi_box = None
            return -1

        key_res = self._key_analyzer.analyze(full_gray, grid, scale, collect_debug=False)
        if key_res.winner_idx >= 0 and self.cfg.track_roi:
            xs = [pt[0] for pt in grid.nodes.values()]
            ys = [pt[1] for pt in grid.nodes.values()]
            margin = int(med_size * 1.4)
            nx1 = max(0, int(min(xs)) - margin)
            ny1 = max(0, int(min(ys)) - margin)
            nx2 = min(sw_g, int(max(xs)) + margin)
            ny2 = min(sh_g, int(max(ys)) + margin)
            self._last_roi_box = (nx1, ny1, nx2 - nx1, ny2 - ny1)
        elif key_res.winner_idx < 0:
            self._last_roi_box = None

        return key_res.winner_idx

    def detect_detailed(self, image: Union[np.ndarray, str]) -> DetectionReport:
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()

        full_gray = self._prep.prepare_gray(image)
        if full_gray is None:
            return DetectionReport(
                success=False, winner_idx=-1, error_msg="Некорректное изображение или файл не найден"
            )

        small_gray, scale = self._prep.resize_working(full_gray)
        t1 = time.perf_counter()
        timings["1_load_resize"] = (t1 - t_start) * 1000.0

        roi_box = self._roi_seg.segment(small_gray)
        rx, ry, rw, rh = roi_box
        blobs, med_size, norm_roi = self._blob_ext.extract(
            small_gray[ry:ry + rh, rx:rx + rw], (rx, ry)
        )
        t2 = time.perf_counter()
        timings["2_roi_and_blobs"] = (t2 - t1) * 1000.0

        if len(blobs) < self.cfg.min_total_nodes:
            timings["total"] = (t2 - t_start) * 1000.0
            timings["algo_only"] = timings["total"] - timings["1_load_resize"]
            return DetectionReport(
                False, -1, error_msg="Мало кандидатов",
                timings_ms=timings, roi_box=roi_box, scale=scale,
            )

        prober_factory = make_local_prober_factory(small_gray, norm_roi, roi_box, self.cfg)
        try:
            grid = build_and_expand_grid(blobs, med_size, self.cfg, prober_factory, raise_on_err=True)
        except ValueError as exc:
            t3 = time.perf_counter()
            timings["3_build_grid"] = (t3 - t2) * 1000.0
            timings["total"] = (t3 - t_start) * 1000.0
            timings["algo_only"] = timings["total"] - timings["1_load_resize"]
            return DetectionReport(
                False, -1, error_msg=str(exc),
                timings_ms=timings, roi_box=roi_box, scale=scale,
            )

        t3 = time.perf_counter()
        timings["3_build_grid"] = (t3 - t2) * 1000.0

        key_res = self._key_analyzer.analyze(full_gray, grid, scale, collect_debug=True)
        t4 = time.perf_counter()
        timings["4_corners_and_keys"] = (t4 - t3) * 1000.0
        timings["total"] = (t4 - t_start) * 1000.0
        timings["algo_only"] = timings["total"] - timings["1_load_resize"]

        winner_idx = key_res.winner_idx
        success = (len(grid.nodes) >= self.cfg.min_total_nodes) and (winner_idx >= 0)
        return DetectionReport(
            success=success,
            winner_idx=winner_idx,
            corner_code=CORNER_CODES[winner_idx] if winner_idx >= 0 else "NONE",
            corner_name=CORNER_NAMES[winner_idx] if winner_idx >= 0 else "НЕ ОПРЕДЕЛЕНО",
            error_msg="" if success else "Не распознаны ключи",
            chip_votes=key_res.chip_votes,
            confidence=key_res.confidence,
            grid_shape=grid.grid_shape,
            total_nodes=len(grid.nodes),
            detected_nodes=grid.detected_nodes,
            timings_ms=timings,
            chips=key_res.chips_debug,
            roi_box=roi_box,
            scale=scale,
        )

    def extract_chip_crops(
        self,
        image: Union[np.ndarray, str],
        source: str = "original",
        pad_ratio: float = 0.25,
        align: bool = False,
        output_size: Optional[Tuple[int, int]] = None,
        only_verified: bool = True,
    ) -> List[ChipCrop]:
        """Быстрое извлечение вырезок всех чипов на пластине (Шаги 1-3, без анализа ключей)."""
        full_gray = self._prep.prepare_gray(image)
        if full_gray is None:
            return []

        small_gray, scale = self._prep.resize_working(full_gray)
        roi_box = self._roi_seg.segment(small_gray)
        rx, ry, rw, rh = roi_box
        blobs, med_size, norm_roi = self._blob_ext.extract(
            small_gray[ry:ry + rh, rx:rx + rw], (rx, ry)
        )
        if len(blobs) < self.cfg.min_total_nodes:
            return []

        prober_factory = make_local_prober_factory(small_gray, norm_roi, roi_box, self.cfg)
        grid = build_and_expand_grid(blobs, med_size, self.cfg, prober_factory, raise_on_err=False)
        if grid is None:
            return []

        return extract_crops_from_grid(
            full_gray=full_gray,
            norm_roi=norm_roi,
            roi_box=roi_box,
            grid=grid,
            scale=scale,
            source=source,
            pad_ratio=pad_ratio,
            align=align,
            output_size=output_size,
            only_verified=only_verified,
        )