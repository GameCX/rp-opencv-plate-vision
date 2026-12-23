#!/usr/bin/env python3
"""Запуск живого предпросмотра с камеры Falcon + детектор plate_vision."""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

# Позволяем запускать скрипт из любой директории
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from falcon_camera import FalconCamera, FalconCameraConfig
from plate_vision import DetectorConfig, PlateOrientationPipeline


def draw_overlay(frame_bgr: np.ndarray, report, proc_ms: float, fps: float, scale: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    pw, ph = max(1, int(w * scale)), max(1, int(h * scale))
    vis = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA) if scale != 1.0 else frame_bgr.copy()

    if report is not None:
        rx, ry, rw, rh = report.roi_box
        if rw > 0 and rh > 0 and report.scale > 0:
            k = scale / report.scale
            cv2.rectangle(
                vis,
                (int(rx * k), int(ry * k)),
                (int((rx + rw) * k), int((ry + rh) * k)),
                (255, 180, 0),
                1,
            )

        for chip in report.chips:
            cx = int(chip.center[0] * scale)
            cy = int(chip.center[1] * scale)
            cv2.circle(vis, (cx, cy), 3, (0, 255, 0), -1)

            if chip.key_corner_idx >= 0 and len(chip.corners) == 4:
                # corners хранятся как (TL, TR, BR, BL), а key_corner_idx: 0=TL, 1=TR, 2=BL, 3=BR
                map_idx = (0, 1, 3, 2)[chip.key_corner_idx]
                kx = int(chip.corners[map_idx][0] * scale)
                ky = int(chip.corners[map_idx][1] * scale)
                cv2.circle(vis, (kx, ky), 5, (0, 0, 255), -1)

        status_color = (0, 255, 0) if report.success else (0, 0, 255)
        status_text = (
            f"KEY: {report.corner_code} | conf: {report.confidence:.2f}"
            if report.success
            else f"NO DETECTION: {report.error_msg}"
        )
        algo_ms = report.timings_ms.get("algo_only", proc_ms)
        perf_text = (
            f"Algo: {algo_ms:.1f} ms | Total: {proc_ms:.1f} ms | FPS: {fps:.1f} | "
            f"Grid: {report.grid_shape[0]}x{report.grid_shape[1]} ({report.detected_nodes}/{report.total_nodes})"
        )
    else:
        status_color = (255, 220, 0)
        status_text = "RAW PREVIEW (detection paused)"
        perf_text = f"Resolution: {w}x{h} | FPS: {fps:.1f}"

    cv2.rectangle(vis, (0, 0), (pw, 72), (20, 20, 20), -1)
    cv2.putText(vis, status_text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    cv2.putText(vis, perf_text, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
    cv2.putText(
        vis,
        "[q/ESC] quit  |  [s] save raw frame  |  [d] toggle detection",
        (10, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (160, 160, 160),
        1,
    )
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Временный предпросмотр Falcon + plate_vision")
    parser.add_argument("--sdk-dir", default=None, help="Путь к папке с falcon_sdk.*.so")
    parser.add_argument("--preview-scale", type=float, default=0.65, help="Масштаб окна (0.1..1.0)")
    parser.add_argument("--save-dir", default="debug_frames", help="Куда сохранять кадры по клавише 's'")
    parser.add_argument("--no-detect", action="store_true", help="Запустить только чистую картинку без детектора")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    detect_enabled = not args.no_detect
    detector = PlateOrientationPipeline(DetectorConfig(image_format="bgr", track_roi=False))

    win_name = "Falcon Camera - plate_vision preview"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    t_prev = time.perf_counter()
    saved_cnt = 0

    try:
        with FalconCamera(FalconCameraConfig(sdk_dir=args.sdk_dir)) as cam:
            while True:
                frame = cam.read_frame(timeout_s=2.0)
                if frame is None:
                    print("[Preview] Таймаут ожидания кадра от Falcon...")
                    continue

                if detect_enabled:
                    t0 = time.perf_counter()
                    report = detector.detect_detailed(frame)
                    proc_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    report = None
                    proc_ms = 0.0

                now = time.perf_counter()
                fps = 1.0 / max(1e-5, now - t_prev)
                t_prev = now

                vis = draw_overlay(frame, report, proc_ms, fps, args.preview_scale)
                cv2.imshow(win_name, vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("d"):
                    detect_enabled = not detect_enabled
                if key == ord("s"):
                    save_dir.mkdir(parents=True, exist_ok=True)
                    saved_cnt += 1
                    out_path = save_dir / f"falcon_{int(time.time())}_{saved_cnt:03d}.png"
                    cv2.imwrite(str(out_path), frame)
                    print(f"[Preview] Сохранён кадр: {out_path}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()