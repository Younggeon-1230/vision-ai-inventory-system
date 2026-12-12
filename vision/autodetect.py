"""화면 전체 탐지 결과로 구역 후보를 만드는 순수 함수들 (SAM 3·Flask와 무관, 테스트하기 쉽게 분리).

탐지 박스는 "현재 재고가 있는 부분"만 감싸므로, 후보 구역은 측정 방향 쪽으로 여유 공간을 더해
현재 재고율이 약 80%가 되도록 만든다.

박스는 모두 (x1, y1, x2, y2) 프레임 픽셀 좌표다. 탐지 결과는 (x1, y1, x2, y2, score).
"""

from __future__ import annotations

import os

GROUP_EXPAND = 0.3  # 박스를 각자 크기의 30%만큼 넓혀 겹치면 같은 묶음 (좌우·상하로 15%씩)
MIN_AREA_RATIO = 0.005  # 프레임 면적의 0.5% 미만 후보는 버린다
FILL_RATIO = 0.8  # 후보 구역 안에서 현재 재고가 차지하는 비율 (재고율 약 80%)
SIDEWAYS_KEEP = 0.6  # 꽂기 후보는 세로를 가운데 60%만 쓴다
IOU_LIMIT = 0.5
MIN_CANDIDATE_SCORE = 0.5  # 후보(묶음)의 최고 점수가 이보다 낮으면 버린다 (환경변수 VISION_AUTODETECT_MIN_SCORE)
DEFAULT_FILL = 80.0  # "현재 재고 가정" 기본값 (%)
FILL_RANGE = (30.0, 100.0)
NEIGHBOR_GAP = 4  # 여유 공간이 이웃 박스 앞에서 멈출 때 남기는 간격 (px)
CONTAINS_RATIO = 0.5  # 낮은 우선순위 박스가 확정 박스를 이만큼 이상 품으면 버린다
COVERED_RATIO = 0.3  # 낮은 우선순위 박스가 확정 영역과 이만큼 이상 겹치면 버린다


def min_candidate_score() -> float:
    try:
        return float(os.environ.get("VISION_AUTODETECT_MIN_SCORE", MIN_CANDIDATE_SCORE))
    except ValueError:
        return MIN_CANDIDATE_SCORE


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter_area(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def suppress_overlaps(detections: dict, catalog: list[dict]) -> dict:
    """인스턴스 박스 단위로 겹침을 정리한다 (묶기 전에 실행).

    우선순위가 높은 품목의 인스턴스를 먼저 "확정 영역"으로 두고, 더 낮은 우선순위의 인스턴스는
    (a) 확정 박스의 50% 이상을 품고 있거나 (b) 자기 박스의 30% 이상이 확정 박스와 겹치면 버린다.
    (스프링 노트를 통째로 감싼 book 박스가 노트를 빼앗는 일을 막는다.) 같은 우선순위끼리는 건드리지 않는다.
    (b)는 박스 하나씩의 겹침 중 가장 큰 값으로 본다.
    """
    prio = {item["prompt"]: item.get("priority", 1) for item in catalog}
    out = {p: list(d) for p, d in detections.items()}
    confirmed: list[tuple] = []
    for level in sorted(set(prio.values()), reverse=True):
        newly: list[tuple] = []
        for prompt, dets in out.items():
            if prio.get(prompt, 1) != level:
                continue
            kept = []
            for d in dets:
                if any(
                    area(c) > 0 and inter_area(c, d) / area(c) >= CONTAINS_RATIO
                    or area(d) > 0 and inter_area(c, d) / area(d) >= COVERED_RATIO
                    for c in confirmed
                ):
                    continue
                kept.append(d)
            out[prompt] = kept
            newly.extend(kept)
        confirmed.extend(newly)
    return out


def group_boxes(boxes, expand: float = GROUP_EXPAND) -> list[list[int]]:
    """겹치는(넓힌 뒤 기준) 박스끼리 묶는다 (union-find). 묶음마다 박스 번호 목록을 돌려준다."""
    n = len(boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = []
    for x1, y1, x2, y2 in (b[:4] for b in boxes):
        mx, my = (x2 - x1) * expand / 2, (y2 - y1) * expand / 2
        grown.append((x1 - mx, y1 - my, x2 + mx, y2 + my))

    for i in range(n):
        for j in range(i + 1, n):
            a, b = grown[i], grown[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def union_box(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def pick_group(dets) -> tuple[tuple, float, int] | None:
    """같은 프롬프트의 탐지들을 묶고, 전체 면적이 가장 큰 묶음의 (박스, 최고 점수, 인스턴스 수)를 돌려준다."""
    if not dets:
        return None
    best = None
    for idx in group_boxes(dets):
        box = union_box([dets[i] for i in idx])
        area = (box[2] - box[0]) * (box[3] - box[1])
        if best is None or area > best[0]:
            best = (area, box, max(dets[i][4] for i in idx), len(idx))
    return best[1], best[2], best[3]


def add_headroom(
    box, direction: str, frame_w: int, frame_h: int, fill: float = DEFAULT_FILL, obstacles=()
) -> tuple[float, float, float, float]:
    """측정 방향 쪽으로 여유 공간을 더한다 (현재 재고가 구역의 fill%가 되도록).

    - 프레임 밖은 잘라내고, 넓혀 가는 방향에 다른 박스(obstacles, 원래 탐지 박스)가 있으면 그 앞 4px에서 멈춘다.
    - fill=100이면 여유 공간 없이 박스 그대로다.
    - 꽂기(right/left)는 세로를 가운데 60%로 줄인다.
    """
    if not FILL_RANGE[0] <= fill <= FILL_RANGE[1]:
        raise ValueError(f"현재 재고 가정은 {FILL_RANGE[0]:g}~{FILL_RANGE[1]:g}% 사이여야 합니다.")
    ratio = fill / 100.0
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if direction == "up":
        top = y2 - h / ratio
        for o in obstacles:
            if o[2] > x1 and o[0] < x2 and o[3] <= y1:  # 위쪽에 있는 이웃
                top = max(top, min(o[3] + NEIGHBOR_GAP, y1))
        y1 = top
    elif direction in ("right", "left"):
        cy = (y1 + y2) / 2
        ty1, ty2 = cy - h * SIDEWAYS_KEEP / 2, cy + h * SIDEWAYS_KEEP / 2
        beside = [o for o in obstacles if o[3] > ty1 and o[1] < ty2]
        if direction == "right":
            edge = x1 + w / ratio
            for o in beside:
                if o[0] >= x2:
                    edge = min(edge, max(o[0] - NEIGHBOR_GAP, x2))
            x2 = edge
        else:
            edge = x2 - w / ratio
            for o in beside:
                if o[2] <= x1:
                    edge = max(edge, min(o[2] + NEIGHBOR_GAP, x1))
            x1 = edge
        y1, y2 = ty1, ty2
    else:
        raise ValueError(f"알 수 없는 방향: {direction}")
    return max(0.0, x1), max(0.0, y1), min(float(frame_w), x2), min(float(frame_h), y2)


def build_candidates(
    detections: dict,
    catalog: list[dict],
    frame_w: int,
    frame_h: int,
    exclude_names=(),
    min_score: float | None = None,
    fills: dict | None = None,
) -> list[dict]:
    """detections: {프롬프트: [(x1,y1,x2,y2,score), ...]} → 후보 구역 목록 (점수 높은 순).

    fills: {품목 이름: 현재 재고 가정 %}. 없으면 80%.
    """
    skip = set(exclude_names)
    fills = fills or {}
    min_score = min_candidate_score() if min_score is None else min_score
    detections = suppress_overlaps(detections, catalog)

    picks = []  # (품목, 원래 탐지 박스, 점수, 인스턴스 수)
    for item in catalog:
        if item["name"] in skip:
            continue
        picked = pick_group(detections.get(item["prompt"]) or [])
        if picked is None:
            continue
        box, score, instances = picked
        if score < min_score or area(box) < MIN_AREA_RATIO * frame_w * frame_h:
            continue
        picks.append((item, box, score, instances))

    cands = []
    for i, (item, box, score, instances) in enumerate(picks):
        fill = float(fills.get(item["name"], DEFAULT_FILL))
        others = [p[1] for j, p in enumerate(picks) if j != i]
        x1, y1, x2, y2 = add_headroom(box, item["direction"], frame_w, frame_h, fill, others)
        x, y, w, h = int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))
        if w < 10 or h < 10:
            continue
        cands.append(
            {
                "name": item["name"],
                "prompt": item["prompt"],
                "direction": item["direction"],
                "threshold": item["threshold"],
                "x": x, "y": y, "w": w, "h": h,
                "score": round(float(score), 3),
                "instances": instances,
                "assumed_fill": fill,
            }
        )

    kept: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        cb = (c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"])
        if all(iou(cb, (k["x"], k["y"], k["x"] + k["w"], k["y"] + k["h"])) < IOU_LIMIT for k in kept):
            kept.append(c)
    return kept
