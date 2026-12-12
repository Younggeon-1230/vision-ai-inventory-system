"""화면 전체 탐지 결과로 구역 후보를 만드는 순수 함수들 (SAM 3·Flask와 무관, 테스트하기 쉽게 분리).

탐지 박스는 "현재 재고가 있는 부분"만 감싸므로, 후보 구역은 측정 방향 쪽으로 여유 공간을 더해
현재 재고율이 약 80%가 되도록 만든다.

박스는 모두 (x1, y1, x2, y2) 프레임 픽셀 좌표다. 탐지 결과는 (x1, y1, x2, y2, score).
"""

from __future__ import annotations

GROUP_EXPAND = 0.3  # 박스를 각자 크기의 30%만큼 넓혀 겹치면 같은 묶음 (좌우·상하로 15%씩)
MIN_AREA_RATIO = 0.005  # 프레임 면적의 0.5% 미만 후보는 버린다
FILL_RATIO = 0.8  # 후보 구역 안에서 현재 재고가 차지하는 비율 (재고율 약 80%)
SIDEWAYS_KEEP = 0.6  # 꽂기 후보는 세로를 가운데 60%만 쓴다
IOU_LIMIT = 0.5


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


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


def add_headroom(box, direction: str, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
    """측정 방향 쪽으로 여유 공간을 더한다. 프레임 밖은 잘라낸다. 꽂기는 세로를 가운데 60%로 줄인다."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if direction == "up":
        y1 = y2 - h / FILL_RATIO
    elif direction == "right":
        x2 = x1 + w / FILL_RATIO
        cy = (y1 + y2) / 2
        y1, y2 = cy - h * SIDEWAYS_KEEP / 2, cy + h * SIDEWAYS_KEEP / 2
    elif direction == "left":
        x1 = x2 - w / FILL_RATIO
        cy = (y1 + y2) / 2
        y1, y2 = cy - h * SIDEWAYS_KEEP / 2, cy + h * SIDEWAYS_KEEP / 2
    else:
        raise ValueError(f"알 수 없는 방향: {direction}")
    return max(0.0, x1), max(0.0, y1), min(float(frame_w), x2), min(float(frame_h), y2)


def build_candidates(detections: dict, catalog: list[dict], frame_w: int, frame_h: int, exclude_names=()) -> list[dict]:
    """detections: {프롬프트: [(x1,y1,x2,y2,score), ...]} → 후보 구역 목록 (점수 높은 순)."""
    skip = set(exclude_names)
    cands = []
    for item in catalog:
        if item["name"] in skip:
            continue
        picked = pick_group(detections.get(item["prompt"]) or [])
        if picked is None:
            continue
        box, score, instances = picked
        if (box[2] - box[0]) * (box[3] - box[1]) < MIN_AREA_RATIO * frame_w * frame_h:
            continue
        x1, y1, x2, y2 = add_headroom(box, item["direction"], frame_w, frame_h)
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
            }
        )

    kept: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        cb = (c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"])
        if all(iou(cb, (k["x"], k["y"], k["x"] + k["w"], k["y"] + k["h"])) < IOU_LIMIT for k in kept):
            kept.append(c)
    return kept
