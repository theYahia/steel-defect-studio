"""Unit test for the binary-mask → YOLO-seg polygon conversion. Needs cv2 + numpy, no GPU."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from steel_studio.data_steel import _mask_to_polygons


def test_rectangle_mask_to_polygon(tmp_path):
    # 200x200 mask with a filled rectangle in the middle-right region.
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[40:160, 100:180] = 255
    p = tmp_path / "m.png"
    cv2.imwrite(str(p), mask)

    polys = _mask_to_polygons(p)
    assert len(polys) == 1, "one connected component expected"
    poly = polys[0]
    assert len(poly) >= 8 and len(poly) % 2 == 0
    xs, ys = poly[0::2], poly[1::2]
    assert all(0.0 <= v <= 1.0 for v in poly)
    # bounding extent of the polygon should roughly match the rectangle (x:0.5-0.9, y:0.2-0.8)
    assert 0.45 < min(xs) < 0.55 and 0.85 < max(xs) <= 0.95
    assert 0.15 < min(ys) < 0.25 and 0.75 < max(ys) < 0.85


def test_empty_mask_returns_nothing(tmp_path):
    p = tmp_path / "empty.png"
    cv2.imwrite(str(p), np.zeros((100, 100), dtype=np.uint8))
    assert _mask_to_polygons(p) == []


def test_speckle_below_area_threshold_dropped(tmp_path):
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:12, 10:12] = 255  # 4 px² < MIN_CONTOUR_AREA
    p = tmp_path / "speckle.png"
    cv2.imwrite(str(p), mask)
    assert _mask_to_polygons(p) == []
