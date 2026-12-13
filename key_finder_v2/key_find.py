import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import time
import shutil
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Dict, Any
import cv2
import numpy as np

from plate_detector import (
    PlateOrientationDetector,
    DetectorConfig,
    CORNER_CODES,
)

cv2.setNumThreads(1)

GROUP_TO_EXPECTED = {
    "OK": "TOP_LEFT",
    "NOK_flip_180": "TOP_RIGHT",
    "NOK_flip": "BOTTOM_LEFT",
    "NOK_180": "BOTTOM_RIGHT",
}

_WORKER_DETECTOR: PlateOrientationDetector = None  # type: ignore


def _init_worker(cfg: DetectorConfig) -> None:
    cv2.setNumThreads(1)
    global _WORKER_DETECTOR
    _WORKER_DETECTOR = PlateOrientationDetector(cfg)


def _eval_single_image(task: Tuple[str, str, str]) -> Dict[str, Any]:
    fpath, group_name, expected_code = task
    report = _WORKER_DETECTOR.detect_detailed(fpath)

    is_ok = report.success and (report.corner_code == expected_code)
    cap = max(1, report.grid_shape[0] * report.grid_shape[1])
    grid_fill_ratio = (report.detected_nodes / cap) if report.total_nodes > 0 else 0.0
    is_full_grid = (report.detected_nodes >= _WORKER_DETECTOR.cfg.min_total_nodes) and (grid_fill_ratio >= 0.80)

    tot_votes = sum(report.chip_votes)
    exp_idx = CORNER_CODES.index(expected_code)
    honest_key_consensus = (report.chip_votes[exp_idx] / tot_votes) if (is_ok and tot_votes > 0) else 0.0

    return {
        "fpath": fpath,
        "group": group_name,
        "expected": expected_code,
        "predicted": report.corner_code,
        "is_ok": is_ok,
        "error_msg": report.error_msg,
        "detected_nodes": report.detected_nodes,
        "total_nodes": report.total_nodes,
        "grid_fill_pct": grid_fill_ratio * 100.0,
        "is_full_grid": is_full_grid,
        "key_consensus_pct": honest_key_consensus * 100.0,
        "t_load_ms": report.timings_ms.get("1_load_resize", 0.0),
        "t_blobs_ms": report.timings_ms.get("2_roi_and_blobs", 0.0),
        "t_grid_ms": report.timings_ms.get("3_build_grid", 0.0),
        "t_keys_ms": report.timings_ms.get("4_corners_and_keys", 0.0),
        "t_algo_ms": report.timings_ms.get("algo_only", 0.0),
        "t_total_ms": report.timings_ms.get("total", 0.0),
    }


def _calc_stats(values: List[float], decimals: int = 2) -> Dict[str, float]:
    if not values:
        return {"min": 0.0, "p05": 0.0, "avg": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), decimals),
        "p05": round(float(np.percentile(arr, 5)), decimals),
        "avg": round(float(np.mean(arr)), decimals),
        "p95": round(float(np.percentile(arr, 95)), decimals),
        "max": round(float(np.max(arr)), decimals),
    }


def run_full_dataset_test(
    dataset_folders: List[str],
    output_dir: str = "report_leader04",
    workers: int | None = None,
) -> None:
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    tasks: List[Tuple[str, str, str]] = [
        (os.path.join(folder, fname), g_name, exp_code)
        for folder in dataset_folders if os.path.isdir(folder)
        if (exp_code := GROUP_TO_EXPECTED.get(g_name := os.path.basename(os.path.normpath(folder))))
        for fname in sorted(os.listdir(folder)) if fname.lower().endswith(valid_ext)
    ]
    if not tasks:
        print("[ОШИБКА] Изображения в указанных папках датасета не найдены.")
        return

    # Конфигурация лидера key_finder_v18 для разноразмерных цветных JPEG
    cfg = DetectorConfig(
        image_format="auto",
        expected_size=None,
        sample_ratio=0.45,
        perspective_pred=True,
        soft_inner_probe=True,
        fast_mode=False,
    )

    n_workers = workers or min(os.cpu_count() or 4, 8)
    print(f"Загружено кадров: {len(tasks)} | Тест key_finder_v18 (воркеров: {n_workers}, 1 поток/кадр)...\n")

    t_wall = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        records = list(pool.map(_eval_single_image, tasks, chunksize=8))
    elapsed_s = time.perf_counter() - t_wall

    total = len(records)
    ok_records = [r for r in records if r["is_ok"]]
    failed_records = [r for r in records if not r["is_ok"]]
    full_grid_cnt = sum(1 for r in records if r["is_full_grid"])

    # Сводная статистика МИН / P05 / СР / P95 / МАКС
    metrics_table = {
        "Распознано чипов (шт.)": _calc_stats([float(r["detected_nodes"]) for r in records], 1),
        "Заполнение сетки (%)": _calc_stats([r["grid_fill_pct"] for r in records], 2),
        "Голосование за ключ (%) [OK]": _calc_stats([r["key_consensus_pct"] for r in ok_records], 2),
        "Время: поиск ROI+блобов (мс)": _calc_stats([r["t_blobs_ms"] for r in records], 2),
        "Время: сборка сетки (мс)": _calc_stats([r["t_grid_ms"] for r in records], 2),
        "Время: углы и ключи (мс)": _calc_stats([r["t_keys_ms"] for r in records], 2),
        "Время алгоритма итого (мс)": _calc_stats([r["t_algo_ms"] for r in records], 2),
        "Время с чтением файла (мс)": _calc_stats([r["t_total_ms"] for r in records], 2),
    }

    acc_pct = (len(ok_records) / total) * 100.0
    grid_pct = (full_grid_cnt / total) * 100.0

    print(f"Готово за {elapsed_s:.2f} с ({total / max(1e-6, elapsed_s):.1f} кадр/с в {n_workers} потоков).")
    print(f"Общая точность ориентации : {acc_pct:.2f}% ({len(ok_records)}/{total})")
    print(f"Успешная сборка сетки >=80%: {grid_pct:.2f}% ({full_grid_cnt}/{total})\n")

    header = f"{'МЕТРИКА (key_finder_v18)':<32} | {'МИН':>8} | {'P05':>8} | {'СРЕД':>8} | {'P95':>8} | {'МАКС':>8}"
    sep = "=" * len(header)
    print(f"{sep}\n{header}\n{sep}")
    for label, st in metrics_table.items():
        print(f"{label:<32} | {st['min']:>8.2f} | {st['p05']:>8.2f} | {st['avg']:>8.2f} | {st['p95']:>8.2f} | {st['max']:>8.2f}")
    print(f"{sep}\n")

    print("ДЕТАЛЬНАЯ ТОЧНОСТЬ И МИН.ЧИПЫ ПО 4 ОРИЕНТАЦИЯМ:")
    for g_name in GROUP_TO_EXPECTED:
        g_recs = [r for r in records if r["group"] == g_name]
        if not g_recs:
            continue
        g_ok = sum(1 for r in g_recs if r["is_ok"])
        g_min_chips = min(r["detected_nodes"] for r in g_recs)
        g_min_key = min((r["key_consensus_pct"] for r in g_recs if r["is_ok"]), default=0.0)
        g_avg_ms = float(np.mean([r["t_algo_ms"] for r in g_recs]))
        print(
            f"  {g_name:<14} -> Точн: {(g_ok / len(g_recs)) * 100.0:>6.2f}% ({g_ok}/{len(g_recs)}) | "
            f"Мин.чипов: {g_min_chips:>2d} | Мин.ключ: {g_min_key:>6.2f}% | Сред: {g_avg_ms:>5.2f} мс"
        )

    # Показываем топ-5 самых медленных или проблемных по сетке кадров для анализа
    worst_grid = sorted(records, key=lambda x: (x["detected_nodes"], -x["t_algo_ms"]))[:5]
    print("\nТОП-5 КАДРОВ С МИНИМАЛЬНЫМ ЧИСЛОМ ЧИПОВ:")
    for r in worst_grid:
        print(
            f"  {r['detected_nodes']:>2d}/{r['total_nodes']:<2d} ({r['grid_fill_pct']:>5.1f}%) | "
            f"Ключ: {r['key_consensus_pct']:>5.1f}% | {r['t_algo_ms']:>6.2f} мс | {r['fpath']}"
        )

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    with open(os.path.join(output_dir, "summary_leader04.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy_pct": round(acc_pct, 2),
                "ok_count": len(ok_records),
                "total_count": total,
                "full_grid_pct": round(grid_pct, 2),
                "metrics": metrics_table,
                "failed_records": failed_records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    run_full_dataset_test(
        ["dataset/OK", "dataset/NOK_flip_180", "dataset/NOK_flip", "dataset/NOK_180"],
        output_dir="report_leader04",
    )
