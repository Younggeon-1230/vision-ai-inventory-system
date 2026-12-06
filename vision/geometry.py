"""구역(ROI) 좌표와 재고율 계산.

재고율 정의
-----------
사용자가 지정한 구역의 아래쪽 경계를 0%, 위쪽 경계를 100%로 본다.
구역 안에서 물품 마스크가 차지하는 가장 높은 줄(행)을 재고의 윗면으로 보고,
    재고율 = (구역 아래쪽 - 재고 윗면) / 구역 높이 × 100
으로 계산한다.

카메라가 쌓인 물품을 옆에서 바라보고, 구역 아래쪽 경계가 바닥(선반 면)에 맞춰져
있다는 전제다. 실제 거리(cm)를 재는 것이 아니라 구역 높이 대비 비율만 계산한다.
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
    top_y: int | None  # 프레임 좌표 기준 재고 윗면 y (없으면 None)
    coverage: float  # 구역 안 마스크 픽셀 비율 (0~1)


def compute_fill_level(
    roi_mask: np.ndarray,
    roi: Roi,
    min_row_coverage: float = 0.15,
    min_run_rows: int = 3,
) -> LevelResult:
    """구역 크기로 잘린 마스크에서 재고율을 계산한다.

    잡음을 줄이기 위해, 한 줄에서 마스크가 구역 폭의 ``min_row_coverage`` 이상을
    덮는 줄만 "채워진 줄"로 본다. 그리고 아래에서부터 이어진 채워진 줄 덩어리 중
    ``min_run_rows`` 줄 이상 연속된 가장 높은 지점을 재고 윗면으로 쓴다.
    """
    if roi_mask.shape[:2] != (roi.h, roi.w):
        raise ValueError(f"mask shape {roi_mask.shape[:2]} != roi {(roi.h, roi.w)}")

    mask = roi_mask.astype(bool)
    coverage = float(mask.mean()) if mask.size else 0.0
    row_fill = mask.mean(axis=1)  # 각 줄에서 마스크가 차지하는 비율
    filled = row_fill >= min_row_coverage

    if not filled.any():
        return LevelResult(level=0.0, top_y=None, coverage=coverage)

    # 위에서부터 훑어 min_run_rows 이상 연속으로 채워진 첫 지점을 윗면으로 본다.
    run = 0
    top_row = None
    for row in range(roi.h):
        if filled[row]:
            run += 1
            if run >= min_run_rows:
                top_row = row - run + 1
                break
        else:
            run = 0

    if top_row is None:
        return LevelResult(level=0.0, top_y=None, coverage=coverage)

    level = (roi.h - top_row) / roi.h * 100.0
    return LevelResult(level=round(max(0.0, min(100.0, level)), 1), top_y=roi.y + top_row, coverage=coverage)
