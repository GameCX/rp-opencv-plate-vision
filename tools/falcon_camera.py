"""Временная прослойка для работы с камерой SENSING Falcon (NextVPU)."""

from dataclasses import dataclass
import glob
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np


def _ensure_falcon_sdk_in_path(sdk_dir: Optional[str] = None) -> None:
    """Находит папку с falcon_sdk.*.so и добавляет её в sys.path."""
    candidates = []
    if sdk_dir:
        candidates.append(os.path.expanduser(sdk_dir))
    env_dir = os.environ.get("FALCON_SDK_DIR")
    if env_dir:
        candidates.append(os.path.expanduser(env_dir))

    # Типовые пути установки SDK
    candidates.extend([
        os.path.expanduser("~/camera_util/sdk/repo/build"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sdk", "repo", "build"),
        os.getcwd(),
    ])

    for cand in candidates:
        if cand and glob.glob(os.path.join(cand, "falcon_sdk.*.so")):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            return


@dataclass(frozen=True)
class FalconCameraConfig:
    sdk_dir: Optional[str] = None
    log_path: str = "~/camera_util/logs/falcon.log"
    log_max_bytes: int = 50 * 1024 * 1024
    connect_timeout_s: float = 15.0


@dataclass(frozen=True)
class FalconDeviceInfo:
    product: str
    sn: str
    software_version: str


class FalconCamera:
    """Адаптер одной камеры Falcon с простым интерфейсом open / read_frame / close."""

    def __init__(self, config: Optional[FalconCameraConfig] = None) -> None:
        self.cfg = config or FalconCameraConfig()
        self._nvpfm = None
        self._info: Optional[FalconDeviceInfo] = None

    @property
    def info(self) -> Optional[FalconDeviceInfo]:
        return self._info

    def __enter__(self) -> "FalconCamera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def open(self) -> FalconDeviceInfo:
        _ensure_falcon_sdk_in_path(self.cfg.sdk_dir)
        try:
            import falcon_sdk  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Не удалось импортировать falcon_sdk. Проверьте путь FALCON_SDK_DIR "
                "и убедитесь, что используется Python той же версии, под которую собран falcon_sdk.*.so."
            ) from exc

        log_path = os.path.expanduser(self.cfg.log_path)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        nvpfm = falcon_sdk.py_nvpfm()
        rc = nvpfm.init_and_start(log_path, self.cfg.log_max_bytes)
        print(f"[FalconCamera] init_and_start -> {rc}")

        deadline = time.monotonic() + self.cfg.connect_timeout_s
        infos = []
        while time.monotonic() < deadline:
            infos = nvpfm.get_dev_info()
            if infos:
                break
            time.sleep(0.25)

        if not infos:
            nvpfm.stop()
            raise RuntimeError(
                f"Камера Falcon не перечислилась за {self.cfg.connect_timeout_s:.0f} с."
            )

        raw_info = infos[0]
        self._info = FalconDeviceInfo(
            product=str(raw_info.product),
            sn=str(raw_info.sn),
            software_version=str(raw_info.software_version),
        )
        print(
            f"[FalconCamera] подключена: product={self._info.product} "
            f"sn={self._info.sn} ver={self._info.software_version}"
        )

        rgb_ev = (
            falcon_sdk.py_nvpfm.ev_type.RGB
            if hasattr(falcon_sdk.py_nvpfm, "ev_type")
            else falcon_sdk.py_nvpfm.RGB
        )
        nvpfm.set_event_enabled(rgb_ev, True)
        self._nvpfm = nvpfm
        return self._info

    @staticmethod
    def _decode_rgb_event(event) -> Optional[np.ndarray]:
        """Декодирует событие SDK (NV12) в массив BGR uint8."""
        try:
            arr = event.frame_data_array
            h = int(event.frame_height)
            w = int(event.frame_width)
        except Exception:
            return None

        if arr is None or arr.size == 0 or h <= 0 or w <= 0:
            return None

        # RGB с Falcon приходит в формате NV12: (H * 3 / 2) строк шириной W
        nh = (h * 3) // 2
        needed = nh * w
        if arr.size < needed:
            return None

        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)

        nv12 = arr.reshape(-1)[:needed].reshape(nh, w, 1)
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

    def read_frame(self, timeout_s: float = 2.0) -> Optional[np.ndarray]:
        """Возвращает самый свежий BGR-кадр за timeout_s (или None при таймауте)."""
        if self._nvpfm is None:
            raise RuntimeError("Камера не открыта. Сначала вызовите open().")

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                events = self._nvpfm.read_data()
            except Exception as exc:
                print(f"[FalconCamera] read_data error: {exc}")
                time.sleep(0.05)
                continue

            if events:
                # Идём с конца пачки, чтобы сразу взять самый свежий кадр без задержки
                for ev in reversed(events):
                    bgr = self._decode_rgb_event(ev)
                    if bgr is not None:
                        return bgr

            time.sleep(0.005)
        return None

    def close(self) -> None:
        if self._nvpfm is not None:
            try:
                self._nvpfm.stop()
            finally:
                self._nvpfm = None
                print("[FalconCamera] остановлена.")