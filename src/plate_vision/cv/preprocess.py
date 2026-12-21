from typing import Dict, Optional, Tuple, Union
import cv2
import numpy as np
from ..types import DetectorConfig


class BufferPool:
    """Пул переиспользуемых 2D-буферов для снижения аллокаций памяти."""

    def __init__(self) -> None:
        self._pool: Dict[str, np.ndarray] = {}

    def get_2d(self, name: str, h: int, w: int, dtype) -> np.ndarray:
        buf = self._pool.get(name)
        if buf is None or buf.shape[0] < h or buf.shape[1] < w:
            new_h = max(h, buf.shape[0] if buf is not None else 0)
            new_w = max(w, buf.shape[1] if buf is not None else 0)
            buf = np.empty((new_h, new_w), dtype=dtype)
            self._pool[name] = buf
        return buf[:h, :w]


class FramePreprocessor:
    """Подготовка входного кадра и кэширование структурных элементов OpenCV."""

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self._rect_kernels: Dict[int, np.ndarray] = {}
        self._fixed_scale: Optional[float] = None
        self._fixed_small_wh: Optional[Tuple[int, int]] = None

        if cfg.expected_size is not None:
            ew, eh = cfg.expected_size
            sc = cfg.working_max_side / float(max(ew, eh))
            self._fixed_scale = sc
            self._fixed_small_wh = (
                max(16, int(round(ew * sc))),
                max(16, int(round(eh * sc))),
            )

    def prepare_gray(self, image: Union[np.ndarray, str]) -> Optional[np.ndarray]:
        if type(image) is np.ndarray:
            if image.ndim == 2:
                return image if image.size > 0 else None
            if image.size == 0:
                return None
            fmt = self.cfg.image_format
            if fmt == "mono" or image.shape[2] == 1:
                return image[:, :, 0]
            return cv2.cvtColor(
                image, cv2.COLOR_RGB2GRAY if fmt == "rgb" else cv2.COLOR_BGR2GRAY
            )
        if isinstance(image, str):
            return cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if not isinstance(image, np.ndarray) or image.size == 0:
            return None
        return image if image.ndim == 2 else image[:, :, 0]

    def resize_working(self, full_gray: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = full_gray.shape
        if (
            self._fixed_scale is not None
            and self._fixed_small_wh is not None
            and (w, h) == self.cfg.expected_size
        ):
            return (
                cv2.resize(full_gray, self._fixed_small_wh, interpolation=cv2.INTER_AREA),
                self._fixed_scale,
            )
        scale = self.cfg.working_max_side / float(h if h >= w else w)
        return (
            cv2.resize(full_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            scale,
        )

    def get_rect_kernel(self, k: int) -> np.ndarray:
        kern = self._rect_kernels.get(k)
        if kern is None:
            kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            self._rect_kernels[k] = kern
        return kern