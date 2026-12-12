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


# ---------------------------------------------------------------- 품질 개선: 우선순위·최소 점수·이웃·재고 가정
from vision.autodetect import suppress_overlaps  # noqa: E402

PRIO_CATALOG = [
    {"name": "노트", "prompt": "spiral binding", "direction": "right", "threshold": 25, "priority": 2},
    {"name": "A4 용지", "prompt": "book", "direction": "up", "threshold": 25, "priority": 1},
]


def test_suppress_drops_low_priority_box_that_contains_specific_item():
    det = {
        "spiral binding": [(10, 100, 60, 400, 0.8), (70, 100, 120, 400, 0.8)],
        "book": [(0, 90, 200, 410, 0.9), (400, 200, 600, 400, 0.8)],  # 앞의 것은 노트 둘을 품음
    }
    out = suppress_overlaps(det, PRIO_CATALOG)
    assert out["book"] == [(400, 200, 600, 400, 0.8)]
    assert len(out["spiral binding"]) == 2


def test_suppress_drops_box_mostly_covered_and_keeps_same_priority():
    det = {"spiral binding": [(100, 100, 200, 300, 0.8)], "book": [(90, 150, 210, 250, 0.7)]}  # 노트가 book을 덮음
    assert suppress_overlaps(det, PRIO_CATALOG)["book"] == []
    same = [{"name": "A", "prompt": "a", "priority": 1}, {"name": "B", "prompt": "b", "priority": 1}]
    det = {"a": [(0, 0, 100, 100, 0.8)], "b": [(0, 0, 100, 100, 0.7)]}
    assert suppress_overlaps(det, same) == det  # 같은 우선순위는 그대로 (후보 단계에서 IoU로 정리)


def test_build_candidates_book_keeps_only_separate_stack():
    det = {
        "spiral binding": [(10, 100, 60, 400, 0.8), (70, 100, 120, 400, 0.8)],
        "book": [(0, 90, 200, 410, 0.9), (400, 250, 600, 400, 0.8)],
    }
    cands = build_candidates(det, PRIO_CATALOG, FW, FH)
    by = {c["name"]: c for c in cands}
    assert set(by) == {"노트", "A4 용지"}
    assert by["A4 용지"]["x"] == 400 and by["A4 용지"]["instances"] == 1


def test_candidate_below_min_score_is_dropped():
    det = {"a": [(100, 200, 200, 360, 0.45)], "b": [(300, 100, 380, 300, 0.55)]}
    assert [c["name"] for c in build_candidates(det, CATALOG, FW, FH)] == ["B"]
    assert [c["name"] for c in build_candidates(det, CATALOG, FW, FH, min_score=0.4)] == ["B", "A"]


def test_min_score_from_env(monkeypatch):
    det = {"a": [(100, 200, 200, 360, 0.45)]}
    monkeypatch.setenv("VISION_AUTODETECT_MIN_SCORE", "0.4")
    assert [c["name"] for c in build_candidates(det, CATALOG, FW, FH)] == ["A"]


def test_headroom_right_stops_before_neighbor():
    box = (100, 200, 300, 400)
    x1, y1, x2, y2 = add_headroom(box, "right", FW, FH, 80, obstacles=[(340, 150, 500, 450)])
    assert x1 == 100 and x2 == 336  # 이웃(x=340) 앞 4px
    # 위아래로 벗어난 박스는 이웃이 아니다 (꽂기는 세로 가운데 60%만 본다)
    _, _, x2b, _ = add_headroom(box, "right", FW, FH, 80, obstacles=[(340, 0, 500, 190)])
    assert x2b == pytest.approx(100 + 200 / 0.8)


def test_headroom_up_stops_below_neighbor():
    box = (100, 300, 200, 400)
    _, y1, _, y2 = add_headroom(box, "up", FW, FH, 80, obstacles=[(90, 100, 210, 280)])
    assert y2 == 400 and y1 == 284  # 위 이웃의 아래 가장자리(280) 뒤 4px
    assert add_headroom(box, "up", FW, FH, 80, obstacles=[(300, 100, 400, 280)])[1] == pytest.approx(400 - 100 / 0.8)


def test_assumed_fill_100_keeps_box_and_50_doubles():
    box = (100, 200, 200, 360)
    assert add_headroom(box, "up", FW, FH, 100) == (100, 200, 200, 360)
    x1, y1, x2, y2 = add_headroom(box, "up", FW, FH, 50)
    assert y2 == 360 and (y2 - y1) == pytest.approx(320)
    assert add_headroom((10, 100, 110, 300), "left", FW, FH, 50)[0] == 0  # 경계 안에서 자름
    with pytest.raises(ValueError):
        add_headroom(box, "up", FW, FH, 10)


def test_build_candidates_uses_fills_per_item():
    det = {"a": [(100, 200, 200, 360, 0.8)]}
    c = build_candidates(det, CATALOG, FW, FH, fills={"A": 100})[0]
    assert (c["h"], c["assumed_fill"]) == (160, 100.0)
    assert build_candidates(det, CATALOG, FW, FH)[0]["assumed_fill"] == 80.0
