import time
import cv2
import numpy as np
import gi

gi.require_version("Aravis", "0.8")
from gi.repository import Aravis

from plate_detector3 import PlateOrientationDetector, DetectorConfig


# --- НАСТРОЙКИ КАМЕРЫ ---
BINNING = 2               # 1 = полное разрешение (6 Мп), 2 = снижение в 2 раза по осям (1.5 Мп + рост яркости)
INIT_EXPOSURE_US = 4000   # При биннинге 2x2 требуется меньше выдержки (например, 4000 мкс вместо 8000)
INIT_GAIN_DB = 1.0        # Начальное усиление (дБ)
MAX_EXPOSURE_US = 50000   # Максимум ползунка экспозиции (мкс)
MAX_GAIN_X10 = 240        # Максимум ползунка усиления (24.0 дБ)
PREVIEW_SCALE = 0.65      # Масштаб окна предпросмотра (для 1536x1024 удобно 0.65, для полного 0.35)


def setup_camera() -> tuple[Aravis.Camera, Aravis.Stream, int, int, bool]:
    """Инициализация VisCam NS-630UM в режиме Mono8 с аппаратным биннингом."""
    Aravis.update_device_list()
    if Aravis.get_n_devices() == 0:
        raise RuntimeError("Камера VisCam не найдена! Проверьте подключение USB3.")

    cam = Aravis.Camera.new(Aravis.get_device_id(0))
    print(f"Подключена камера: {cam.get_model_name()} (SN: {cam.get_device_id()})")

    # 1. Монохромный режим
    try:
        cam.set_pixel_format(Aravis.PIXEL_FORMAT_MONO_8)
    except Exception as e:
        print(f"Предупреждение Mono8: {e}")

    # 2. Аппаратный биннинг для повышения светочувствительности и скорости
    hw_binning_ok = False
    if BINNING > 1:
        try:
            # Стандартный метод Aravis
            cam.set_binning(BINNING, BINNING)
            bx, by = cam.get_binning()
            hw_binning_ok = (bx == BINNING and by == BINNING)
            print(f"Аппаратный биннинг установлен: {bx}x{by}")
        except Exception as e:
            print(f"Аппаратный биннинг не поддерживается камерой ({e}), включён программный ресайз.")

        # Если камера поддерживает режим суммирования (Sum) вместо усреднения (Average) — включаем Sum для макс. яркости
        if hw_binning_ok and cam.is_feature_available("BinningHorizontalMode"):
            try:
                cam.set_string("BinningHorizontalMode", "Sum")
                cam.set_string("BinningVerticalMode", "Sum")
                print("Режим биннинга: Sum (суммирование заряда пикселей)")
            except Exception:
                pass

    # 3. Отключаем автонастройки
    for feat, val in (("ExposureAuto", "Off"), ("GainAuto", "Off")):
        if cam.is_feature_available(feat):
            cam.set_string(feat, val)

    cam.set_exposure_time(float(INIT_EXPOSURE_US))
    cam.set_gain(float(INIT_GAIN_DB))

    # Получаем актуальное разрешение после применения биннинга
    _, _, cam_w, cam_h = cam.get_region()
    payload = cam.get_payload()

    # Если аппаратный биннинг не сработал, уменьшим кадр программно перед подачей в детектор
    need_sw_downscale = (BINNING > 1 and not hw_binning_ok)
    proc_w = (cam_w // BINNING) if need_sw_downscale else cam_w
    proc_h = (cam_h // BINNING) if need_sw_downscale else cam_h

    print(f"Кадр с камеры: {cam_w}x{cam_h} | В детектор: {proc_w}x{proc_h} | Буфер: {payload} байт")

    stream = cam.create_stream(None, None)
    for _ in range(5):
        stream.push_buffer(Aravis.Buffer.new_allocate(payload))

    cam.start_acquisition()
    return cam, stream, cam_w, cam_h, need_sw_downscale


def draw_overlay(frame_gray: np.ndarray, report, proc_ms: float, fps: float) -> np.ndarray:
    """Отрисовка результатов распознавания для окна предпросмотра."""
    h, w = frame_gray.shape
    pw, ph = int(w * PREVIEW_SCALE), int(h * PREVIEW_SCALE)
    small = cv2.resize(frame_gray, (pw, ph), interpolation=cv2.INTER_AREA)
    vis = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)

    rx, ry, rw, rh = report.roi_box
    if rw > 0 and rh > 0:
        k = PREVIEW_SCALE / report.scale
        cv2.rectangle(
            vis,
            (int(rx * k), int(ry * k)),
            (int((rx + rw) * k), int((ry + rh) * k)),
            (255, 180, 0),
            1,
        )

    for chip in report.chips:
        cx = int(chip.center[0] * PREVIEW_SCALE)
        cy = int(chip.center[1] * PREVIEW_SCALE)
        cv2.circle(vis, (cx, cy), 3, (0, 255, 0), -1)

        if chip.key_corner_idx >= 0 and len(chip.corners) == 4:
            map_idx = (0, 1, 3, 2)[chip.key_corner_idx]
            kx = int(chip.corners[map_idx][0] * PREVIEW_SCALE)
            ky = int(chip.corners[map_idx][1] * PREVIEW_SCALE)
            cv2.circle(vis, (kx, ky), 5, (0, 0, 255), -1)

    status_color = (0, 255, 0) if report.success else (0, 0, 255)
    status_text = (
        f"KEY: {report.corner_code} ({report.corner_name}) | conf: {report.confidence:.2f}"
        if report.success
        else f"NO DETECTION: {report.error_msg}"
    )
    algo_ms = report.timings_ms.get("algo_only", proc_ms)
    perf_text = (
        f"Algo: {algo_ms:.1f} ms | Total: {proc_ms:.1f} ms | FPS: {fps:.1f} | "
        f"Grid: {report.grid_shape[0]}x{report.grid_shape[1]} ({report.detected_nodes}/{report.total_nodes})"
    )

    cv2.rectangle(vis, (0, 0), (pw, 58), (20, 20, 20), -1)
    cv2.putText(vis, status_text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    cv2.putText(vis, perf_text, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return vis


def main():
    cam, stream, cam_w, cam_h, need_sw_downscale = setup_camera()

    proc_w = (cam_w // BINNING) if need_sw_downscale else cam_w
    proc_h = (cam_h // BINNING) if need_sw_downscale else cam_h

    # Фиксируем константные параметры в конфигурации детектора
    cfg = DetectorConfig(
        image_format="mono",
        expected_size=(proc_w, proc_h),
        track_roi=False,
    )
    detector = PlateOrientationDetector(cfg)

    win_name = "VisCam NS-630UM - Plate Orientation"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    last_exp = INIT_EXPOSURE_US
    last_gain = int(INIT_GAIN_DB * 10)

    cv2.createTrackbar("Exposure (us)", win_name, last_exp, MAX_EXPOSURE_US, lambda _: None)
    cv2.createTrackbar("Gain (x0.1 dB)", win_name, last_gain, MAX_GAIN_X10, lambda _: None)

    print("Запуск цикла. Нажмите 'q' или 'ESC' для выхода.")
    t_prev = time.perf_counter()

    try:
        while True:
            cur_exp = max(50, cv2.getTrackbarPos("Exposure (us)", win_name))
            cur_gain = cv2.getTrackbarPos("Gain (x0.1 dB)", win_name)

            if cur_exp != last_exp:
                cam.set_exposure_time(float(cur_exp))
                last_exp = cur_exp

            if cur_gain != last_gain:
                cam.set_gain(cur_gain / 10.0)
                last_gain = cur_gain

            buf = stream.timeout_pop_buffer(1_000_000)
            if buf is None:
                continue

            while True:
                newer_buf = stream.try_pop_buffer()
                if newer_buf is None:
                    break
                stream.push_buffer(buf)
                buf = newer_buf

            if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                stream.push_buffer(buf)
                continue

            raw_data = buf.get_data()
            frame = np.ndarray(buffer=raw_data, dtype=np.uint8, shape=(cam_h, cam_w))

            if need_sw_downscale:
                proc_frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
                stream.push_buffer(buf)
            else:
                proc_frame = frame

            t0 = time.perf_counter()
            report = detector.detect_detailed(proc_frame)
            proc_ms = (time.perf_counter() - t0) * 1000.0

            if not need_sw_downscale:
                stream.push_buffer(buf)

            now = time.perf_counter()
            fps = 1.0 / max(1e-5, now - t_prev)
            t_prev = now

            vis = draw_overlay(proc_frame, report, proc_ms, fps)
            cv2.imshow(win_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    finally:
        cam.stop_acquisition()
        cv2.destroyAllWindows()
        print("Захват остановлен.")


if __name__ == "__main__":
    main()
