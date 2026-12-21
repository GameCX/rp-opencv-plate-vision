import ast
from pathlib import Path
import math
import numpy as np
import pytest

from plate_vision.math.lattice import build_and_expand_grid, estimate_grid_angle_deg
from plate_vision.types import DetectorConfig


def test_math_layer_has_no_cv2_imports():
    """Архитектурный тест-охранник: слой math/ обязан оставаться независимым от OpenCV."""
    math_dir = Path(__file__).resolve().parents[1] / "src" / "plate_vision" / "math"
    for py_file in math_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "cv2", f"Найден import cv2 в {py_file.name}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "cv2", f"Найден from cv2 в {py_file.name}"


@pytest.mark.parametrize("angle_deg", [-44.5, -15.0, 0.0, 12.5, 44.5])
def test_grid_angle_and_shape_on_rotated_lattice(angle_deg: float):
    rows, cols, step = 4, 6, 50.0
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    blobs = []
    for r in range(rows):
        for c in range(cols):
            x = 400.0 + c * step * cos_a - r * step * sin_a
            y = 400.0 + c * step * sin_a + r * step * cos_a
            blobs.append((x, y, 22.0))

    pts = np.array([(b[0], b[1]) for b in blobs], dtype=np.float32)
    est = estimate_grid_angle_deg(pts)

    # Угол с точностью до 90°-симметрии
    diff = ((est - angle_deg + 45.0) % 90.0) - 45.0
    assert abs(diff) < 0.2

    grid = build_and_expand_grid(blobs, med_size=22.0, cfg=DetectorConfig(), prober_factory=None)
    assert grid is not None
    assert sorted(grid.grid_shape) == [rows, cols]
    assert grid.detected_nodes == rows * cols