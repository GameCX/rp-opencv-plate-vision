import json
from pathlib import Path
import cv2
import numpy as np
import pytest

from plate_vision import CORNER_CODES, DetectorConfig, PlateOrientationPipeline


def _make_synthetic_plate(key_corner: int = 1, rows: int = 4, cols: int = 5) -> np.ndarray:
    """Генерирует синтетическую медную пластину с чёрными чипами и меткой ключа."""
    img = np.full((1024, 1280), 195, dtype=np.uint8)
    chip_sz = 64
    step = 115
    x0, y0 = 320, 240

    for r in range(rows):
        for c in range(cols):
            cx = x0 + c * step
            cy = y0 + r * step
            half = chip_sz // 2
            cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), 35, -1)
            # Контрастная метка ключа снаружи нужного угла (0=TL, 1=TR, 2=BL, 3=BR)
            dx = -half - 8 if key_corner in (0, 2) else half + 8
            dy = -half - 8 if key_corner in (0, 1) else half + 8
            cv2.circle(img, (cx + dx, cy + dy), 7, 30, -1)

    return cv2.GaussianBlur(img, (3, 3), 0)


@pytest.mark.parametrize("expected_corner", [0, 1, 2, 3])
def test_pipeline_detects_all_corners_on_synthetic_plate(expected_corner: int):
    frame = _make_synthetic_plate(expected_corner, rows=4, cols=5)
    detector = PlateOrientationPipeline(DetectorConfig(image_format="mono"))

    report = detector.detect_detailed(frame)
    fast_idx = detector.detect_orientation(frame)

    assert report.success is True
    assert report.winner_idx == expected_corner
    assert report.corner_code == CORNER_CODES[expected_corner]
    assert fast_idx == expected_corner
    assert sorted(report.grid_shape) == [4, 5]
    assert report.detected_nodes == 20


def test_extract_chip_crops_returns_aligned_patches():
    frame = _make_synthetic_plate(key_corner=1, rows=4, cols=5)
    detector = PlateOrientationPipeline(DetectorConfig(image_format="mono"))

    crops = detector.extract_chip_crops(
        frame,
        source="original",
        pad_ratio=0.25,
        align=True,
        output_size=(128, 128),
        only_verified=True,
    )

    assert len(crops) == 20
    assert all(c.patch.shape == (128, 128) for c in crops)


def test_blank_frame_returns_no_detection():
    blank = np.full((512, 640), 180, dtype=np.uint8)
    detector = PlateOrientationPipeline(DetectorConfig(image_format="mono"))

    assert detector.detect_orientation(blank) == -1
    report = detector.detect_detailed(blank)
    assert report.success is False
    assert report.winner_idx == -1


def test_real_camera_fixtures_if_present():
    """
    Автоматический прогон реальных кадров, когда вы положите их в tests/fixtures/.
    Формат tests/fixtures/expected.json:
    [{"file": "plate_01.png", "winner_idx": 1, "grid_shape": [4, 5]}]
    """
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    manifest = fixtures_dir / "expected.json"
    if not manifest.exists():
        pytest.skip("Нет реальных снимков в tests/fixtures/expected.json")

    cases = json.loads(manifest.read_text(encoding="utf-8"))
    detector = PlateOrientationPipeline(DetectorConfig(image_format="auto"))

    for case in cases:
        img_path = fixtures_dir / case["file"]
        report = detector.detect_detailed(str(img_path))
        assert report.success is True, f"Не распознан кадр {case['file']}: {report.error_msg}"
        assert report.winner_idx == case["winner_idx"], f"Неверный угол на {case['file']}"
        if "grid_shape" in case:
            assert sorted(report.grid_shape) == sorted(case["grid_shape"])