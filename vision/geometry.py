"""구역(ROI) 좌표와 재고율 계산.

재고율 정의
-----------
사용자가 지정한 구역의 아래쪽 경계를 0%, 위쪽 경계를 100%로 본다.
구역 안에서 물품 마스크가 차지하는 가장 높은 줄(행)을 재고의 윗면으로 보고,
    재고율 = (구역 아래쪽 - 재고 윗면) / 구역 높이 × 100
으로 계산한다.

카메라가 쌓인 물품을 옆에서 바라보고, 구역 아래쪽 경계가 바닥(선반 면)에 맞춰져
있다는 전제다. 실제 거리(cm)를 재는 것이 아니라 구역 높이 대비 비율만 계산한다.

측정 방향 (구역마다 고른다)
---------------------------
- ``up``    쌓기  : 아래 0% → 위 100%      (A4 용지, 박스, 종이컵)
- ``right`` 꽂기  : 왼쪽 0% → 오른쪽 100%  (파일철·바인더를 왼쪽부터 세워 꽂을 때)
- ``left``  꽂기  : 오른쪽 0% → 왼쪽 100%  (오른쪽부터 꽂을 때)
가로 방향은 같은 계산을 줄(행) 대신 칸(열)에 적용한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Roi:
    """원본 프레임 픽셀 좌표의 사각형 구역."""

    x: int
    y: int
    w: int
    h: int

    def clamp(self, frame_w: int, frame_h: int) -> "Roi":
        x = max(0, min(self.x, frame_w - 1))
        y = max(0, min(self.y, frame_h - 1))
        w = max(1, min(self.w, frame_w - x))
        h = max(1, min(self.h, frame_h - y))
        return Roi(x, y, w, h)

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.h, self.x : self.x + self.w]

    def expanded(self, margin_ratio: float, frame_w: int, frame_h: int) -> "Roi":
        mx = int(self.w * margin_ratio)
        my = int(self.h * margin_ratio)
        return Roi(self.x - mx, self.y - my, self.w + 2 * mx, self.h + 2 * my).clamp(frame_w, frame_h)


@dataclass(frozen=True)
class LevelResult:
    level: float  # 0~100 (%)
    top_y: int | None  # 쌓기: 프레임 좌표 기준 재고 윗면 y (없으면 None)
    coverage: float  # 구역 안 마스크 픽셀 비율 (0~1)
    edge_x: int | None = None  # 꽂기: 프레임 좌표 기준 재고 끝 x (없으면 None)


DIRECTIONS = ("up", "right", "left")


def _first_filled_run(filled: np.ndarray, min_run: int) -> int | None:
    """앞에서부터 훑어 min_run 이상 연속으로 채워진 첫 위치."""
    run = 0
    for i, f in enumerate(filled):
        if f:
            run += 1
            if run >= min_run:
                return i - run + 1
        else:
            run = 0
    return None


def compute_fill_level(
    roi_mask: np.ndarray,
    roi: Roi,
    min_row_coverage: float = 0.15,
    min_run_rows: int = 3,
    direction: str = "up",
) -> LevelResult:
    """구역 크기로 잘린 마스크에서 재고율을 계산한다.

    잡음을 줄이기 위해, 한 줄(가로 방향이면 한 칸)에서 마스크가 ``min_row_coverage``
    이상을 덮는 곳만 "채워진 줄"로 본다. 그리고 빈 쪽(쌓기는 위, 꽂기는 반대편 끝)에서
    훑어 ``min_run_rows`` 줄 이상 연속으로 채워진 첫 지점을 재고의 끝으로 쓴다.
    """
    if roi_mask.shape[:2] != (roi.h, roi.w):
        raise ValueError(f"mask shape {roi_mask.shape[:2]} != roi {(roi.h, roi.w)}")
    if direction not in DIRECTIONS:
        raise ValueError(f"알 수 없는 측정 방향: {direction}")

    mask = roi_mask.astype(bool)
    coverage = float(mask.mean()) if mask.size else 0.0
    empty = LevelResult(level=0.0, top_y=None, coverage=coverage)

    if direction == "up":
        filled = mask.mean(axis=1) >= min_row_coverage  # 위 → 아래 순서의 줄
        length = roi.h
    else:
        filled = mask.mean(axis=0) >= min_row_coverage  # 왼쪽 → 오른쪽 순서의 칸
        if direction == "right":  # 왼쪽부터 차므로 빈 쪽(오른쪽)에서 훑는다
            filled = filled[::-1]
        length = roi.w

    k = _first_filled_run(filled, min_run_rows)
    if k is None:
        return empty
    level = round(max(0.0, min(100.0, (length - k) / length * 100.0)), 1)

    if direction == "up":
        return LevelResult(level=level, top_y=roi.y + k, coverage=coverage)
    edge_x = roi.x + (roi.w - k) if direction == "right" else roi.x + k
    return LevelResult(level=level, top_y=None, coverage=coverage, edge_x=edge_x)
