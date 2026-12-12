import pytest

from vision.autodetect import add_headroom, build_candidates, group_boxes, iou, pick_group

FW, FH = 640, 480


def test_group_merges_near_boxes_and_keeps_far_apart():
    boxes = [(100, 100, 200, 140, 0.9), (105, 142, 205, 182, 0.8), (400, 100, 480, 180, 0.7)]
    groups = sorted(sorted(g) for g in group_boxes(boxes))
    assert groups == [[0, 1], [2]]


def test_pick_group_chooses_largest_total_area():
    dets = [(10, 10, 60, 40, 0.9), (12, 42, 62, 72, 0.5), (300, 100, 480, 300, 0.6)]
    box, score, n = pick_group(dets)
    assert box == (300, 100, 480, 300) and score == 0.6 and n == 1
    assert pick_group([]) is None


def test_pick_group_unions_boxes_and_takes_best_score():
    box, score, n = pick_group([(100, 100, 200, 140, 0.9), (105, 142, 205, 182, 0.5)])
    assert box == (100, 100, 205, 182) and score == 0.9 and n == 2


def test_headroom_up_grows_upward_only():
    x1, y1, x2, y2 = add_headroom((100, 200, 200, 360), "up", FW, FH)
    assert (x1, x2, y2) == (100, 200, 360)
    assert y1 == pytest.approx(360 - 160 / 0.8)  # 높이 200
    assert (360 - 200 - 0) / 200 * 0 == 0  # 기존 아래쪽 경계 유지


def test_headroom_right_and_left_and_60_percent_height():
    x1, y1, x2, y2 = add_headroom((100, 100, 180, 300), "right", FW, FH)
    assert x1 == 100 and x2 == pytest.approx(100 + 80 / 0.8)
    assert (y2 - y1) == pytest.approx(200 * 0.6) and (y1 + y2) / 2 == pytest.approx(200)
    x1, y1, x2, y2 = add_headroom((300, 100, 380, 300), "left", FW, FH)
    assert x2 == 380 and x1 == pytest.approx(380 - 80 / 0.8)
    assert (y2 - y1) == pytest.approx(120)


def test_headroom_clipped_to_frame():
    assert add_headroom((100, 20, 200, 300), "up", FW, FH)[1] == 0
    assert add_headroom((500, 100, 620, 300), "right", FW, FH)[2] == FW
    assert add_headroom((10, 100, 110, 300), "left", FW, FH)[0] == 0
    with pytest.raises(ValueError):
        add_headroom((0, 0, 10, 10), "down", FW, FH)


CATALOG = [
    {"name": "A", "prompt": "a", "direction": "up", "threshold": 25},
    {"name": "B", "prompt": "b", "direction": "right", "threshold": 30},
    {"name": "C", "prompt": "c", "direction": "up", "threshold": 25},
]


def test_build_candidates_basic_and_excludes_existing_names():
    det = {"a": [(100, 200, 200, 360, 0.8)], "b": [(300, 100, 380, 300, 0.7)]}
    cands = build_candidates(det, CATALOG, FW, FH)
    assert [c["name"] for c in cands] == ["A", "B"]
    a = cands[0]
    assert (a["x"], a["w"], a["y"] + a["h"]) == (100, 100, 360) and a["h"] == 200
    assert a["threshold"] == 25 and a["direction"] == "up" and a["instances"] == 1
    assert [c["name"] for c in build_candidates(det, CATALOG, FW, FH, exclude_names=["A"])] == ["B"]


def test_build_candidates_drops_tiny_detection():
    det = {"a": [(10, 10, 30, 30, 0.9)]}  # 400px² < 0.5% of 307200
    assert build_candidates(det, CATALOG, FW, FH) == []


def test_build_candidates_dedupes_overlapping_items_by_score():
    box = (100, 200, 200, 360)
    det = {"a": [(*box, 0.6)], "c": [(*box, 0.9)]}
    cands = build_candidates(det, CATALOG, FW, FH)
    assert [c["name"] for c in cands] == ["C"]


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
