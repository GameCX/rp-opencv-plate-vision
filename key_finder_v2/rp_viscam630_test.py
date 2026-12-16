import time
import signal
import sys
import numpy as np

import gi
gi.require_version("Aravis", "0.8")
from gi.repository import Aravis

# Импортируем ваш модуль (предполагается, что файл называется detector.py)
from detector import PlateOrientationDetector, DetectorConfig, CORNER_NAMES


class VisCamCapture:
    """Обёртка над Aravis для захвата кадров по программному триггеру."""

    def __init__(self, exposure_us: float = 15000.0, gain_db: float = 0.0):
        Aravis.update_device_list()
        n_devices = Aravis.get_n_devices()
        if n_devices == 0:
            raise RuntimeError("Камера VisCam / USB3 Vision не найдена. Проверьте кабель USB 3.0 и права udev.")

        device_id = Aravis.get_device_id(0)
        print(f"[CAM] Подключение к камере: {device_id}")
        self.camera = Aravis.Camera.new(device_id)

        # Настройка монохромного формата 8 бит и полного разрешения
        self.camera.set_pixel_format(Aravis.PIXEL_FORMAT_MONO_8)
        _, _, width, height = self.camera.get_region()
        self.width = width
        self.height = height
        print(f"[CAM] Разрешение: {self.width}x{self.height}, формат: Mono8")

        # Фиксируем экспозицию и усиление для стабильности и скорости
        try:
            self.camera.set_exposure_time_auto(Aravis.Auto.OFF)
            self.camera.set_exposure_time(exposure_us)
            self.camera.set_gain_auto(Aravis.Auto.OFF)
            self.camera.set_gain(gain_db)
        except Exception as e:
            print(f"[CAM] Предупреждение при настройке экспозиции/усиления: {e}")

        # Включаем программный триггер (кадр снимается ровно по запросу цикла)
        self.camera.set_trigger("Software")

        # Создаём поток и буферы
        self.stream = self.camera.create_stream(None, None)
        payload = self.camera.get_payload()
        for _ in range(4):
            self.stream.push_buffer(Aravis.Buffer.new_allocate(payload))

        self.camera.start_acquisition()
        self._running = True

    def grab_frame(self, timeout_us: int = 1_000_000) -> np.ndarray:
        """Делает снимок по программному триггеру и возвращает 2D numpy uint8 массив."""
        self.camera.software_trigger()
        buf = self.stream.timeout_pop_buffer(timeout_us)
        if buf is None:
            raise TimeoutError("Таймаут ожидания кадра от камеры")

        try:
            status = buf.get_status()
            if status != Aravis.BufferStatus.SUCCESS:
                raise RuntimeError(f"Ошибка буфера кадра: {status}")

            data = buf.get_data()
            # Создаём view без лишнего копирования памяти и делаем .copy() только под размер кадра
            frame = np.frombuffer(data, dtype=np.uint8).reshape((self.height, self.width)).copy()
            return frame
        finally:
            # Обязательно возвращаем буфер обратно в пул потока
            self.stream.push_buffer(buf)

    def close(self):
        if getattr(self, "_running", False):
            self._running = False
            try:
                self.camera.stop_acquisition()
            except Exception:
                pass
            print("[CAM] Захват остановлен.")


def format_stats(times_ms: list[float]) -> str:
    arr = np.asarray(times_ms, dtype=np.float64)
    cur = arr[-1]
    t_min = float(np.min(arr))
    p05 = float(np.percentile(arr, 5))
    mean = float(np.mean(arr))
    p95 = float(np.percentile(arr, 95))
    t_max = float(np.max(arr))
    return (
        f"тек: {cur:5.1f} | min: {t_min:5.1f} | p5: {p05:5.1f} | "
        f"avg: {mean:5.1f} | p95: {p95:5.1f} | max: {t_max:5.1f} мс"
    )


def main():
    # Настраиваем камеру (подберите exposure_us под ваше освещение)
    cam = VisCamCapture(exposure_us=12000.0, gain_db=0.0)

    # Инициализируем детектор под точное разрешение камеры и монохромный вход
    cfg = DetectorConfig(
        image_format="mono",
        expected_size=(cam.width, cam.height),
        fast_mode=True,
    )
    detector = PlateOrientationDetector(cfg)

    algo_times: list[float] = []
    cycle_times: list[float] = []

    stop_flag = False

    def handle_sigint(sig, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, handle_sigint)
    print("\nЗапуск цикла распознавания. Нажмите Ctrl+C для остановки и вывода итоговой сводки.\n")

    frame_idx = 0
    try:
        while not stop_flag:
            t_cycle_start = time.perf_counter()

            # 1. Получаем новый кадр с камеры
            frame = cam.grab_frame()

            # 2. Замеряем чистое время работы детектора
            t_algo_start = time.perf_counter()
            winner_idx = detector.detect_orientation(frame)
            t_algo_end = time.perf_counter()

            algo_ms = (t_algo_end - t_algo_start) * 1000.0
            cycle_ms = (t_algo_end - t_cycle_start) * 1000.0

            algo_times.append(algo_ms)
            cycle_times.append(cycle_ms)
            frame_idx += 1

            res_str = f"{winner_idx} ({CORNER_NAMES[winner_idx]})" if winner_idx >= 0 else "-1 (НЕ НАЙДЕНО)"
            print(
                f"#{frame_idx:04d} | Ответ: {res_str:<22} | "
                f"Алго [{format_stats(algo_times)}] | "
                f"Цикл+Камера [{cycle_ms:5.1f} мс]"
            )

    finally:
        cam.close()
        if algo_times:
            print("\n" + "=" * 85)
            print(f"ИТОГОВАЯ СТАТИСТИКА ПО {len(algo_times)} КАДРАМ:")
            print(f"Чистая обработка (detect_orientation): {format_stats(algo_times)}")
            print(f"Полный цикл (захват USB3 + обработка): {format_stats(cycle_times)}")
            print("=" * 85)


if __name__ == "__main__":
    main()
