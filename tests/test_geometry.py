import numpy as np
import pytest

from vision.geometry import Roi, compute_fill_level
from vision.segmenters import BackgroundSegmenter

from .synthetic import ROI, scene


def test_fill_level_two_thirds():
    roi = Roi(0, 100, 100, 300)
    mask = np.zeros((300, 100), bool)
    mask[100:, 20:80] = True  # 아래에서 200px 채움
    res = compute_fill_level(mask, roi)
    assert res.level == pytest.approx(66.7, abs=0.1)
    assert res.top_y == 200


def test_fill_level_empty_and_noise():
    roi = Roi(0, 0, 100, 100)
    assert compute_fill_level(np.zeros((100, 100), bool), roi).level == 0.0
    mask = np.zeros((100, 100), bool)
    mask[5, 0:60] = True  # 한 줄짜리 잡음은 윗면으로 보지 않는다
    mask[50:, 10:90] = True
    assert compute_fill_level(mask, roi).level == pytest.approx(50.0)


def test_mask_shape_must_match():
    with pytest.raises(ValueError):
        compute_fill_level(np.zeros((10, 10), bool), Roi(0, 0, 20, 20))


@pytest.mark.parametrize("stack_px, expected", [(200, 66.7), (290, 96.7), (90, 30.0)])
def test_background_segmenter_on_synthetic_books(stack_px, expected):
    roi = Roi(**ROI)
    seg = BackgroundSegmenter()
    seg.calibrate(1, scene(200), roi)
    result = seg.segment(scene(stack_px), roi, "book", zone_id=1)
    assert compute_fill_level(result.mask, roi).level == pytest.approx(expected, abs=2.0)


def test_fill_level_horizontal_from_left():
    roi = Roi(100, 0, 200, 100)
    mask = np.zeros((100, 200), bool)
    mask[10:, :60] = True  # 왼쪽부터 60px(30%) 꽂힘
    res = compute_fill_level(mask, roi, direction="right")
    assert res.level == pytest.approx(30.0) and res.edge_x == 160 and res.top_y is None


def test_fill_level_horizontal_from_right():
    roi = Roi(100, 0, 200, 100)
    mask = np.zeros((100, 200), bool)
    mask[10:, 150:] = True  # 오른쪽부터 50px(25%) 꽂힘
    res = compute_fill_level(mask, roi, direction="left")
    assert res.level == pytest.approx(25.0) and res.edge_x == 250


def test_unknown_direction():
    with pytest.raises(ValueError):
        compute_fill_level(np.zeros((10, 10), bool), Roi(0, 0, 10, 10), direction="down")


@pytest.mark.parametrize("count, expected", [(7, 70.0), (3, 30.0), (9, 90.0)])
def test_background_segmenter_on_standing_binders(count, expected):
    from .synthetic import SHELF_ROI, binders

    roi = Roi(**SHELF_ROI)
    seg = BackgroundSegmenter()
    seg.calibrate(1, binders(7), roi, direction="right")  # 빈 쪽(오른쪽 끝) 색을 배경으로
    result = seg.segment(binders(count), roi, "binder", zone_id=1, direction="right")
    assert compute_fill_level(result.mask, roi, direction="right").level == pytest.approx(expected, abs=2.0)
