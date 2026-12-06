"""구역 안의 움직임 감지 (Optical Flow).

Farneback dense optical flow로 구역 안 평균 움직임 크기를 계산한다.
움직임이 일정 크기를 넘으면 "움직이는 중", 일정 프레임 동안 잠잠하면 "안정"으로 본다.
연산량을 줄이기 위해 구역만 잘라 작은 해상도로 줄여서 계산한다.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import Roi

_WORK_WIDTH = 160  # 움직임 계산용 축소 폭(px)

CHANGED_RATIO = 0.01  # 구역의 1%가 바뀌면 점수 1.0
DIFF_LEVEL = 25  # 밝기 차이가 이보다 크면 "바뀐 픽셀"


class MotionDetector:
    def __init__(self) -> None:
        self._prev: np.ndarray | None = None
        self._prev_roi: Roi | None = None
        self.last_flow = 0.0
        self.last_changed = 0.0
        self.last_dy = 0.0

    def reset(self) -> None:
        self._prev = None
        self._prev_roi = None

    def _prepare(self, frame_bgr: np.ndarray, roi: Roi) -> np.ndarray:
        crop = roi.crop(frame_bgr)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale = _WORK_WIDTH / max(1, gray.shape[1])
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def update(self, frame_bgr: np.ndarray, roi: Roi) -> float:
        """구역의 움직임 점수를 돌려준다. 1.0 이상이면 "움직임"으로 본다.

        - 변화 픽셀 비율: 밝기가 크게 바뀐 픽셀이 구역의 CHANGED_RATIO 이상이면 점수 1.0.
          카메라 잡음에 강해서 움직임 시작·종료 판단에 쓴다.
        - Optical Flow: 바뀐 픽셀 위치의 평균 이동량과 세로 방향을 기록한다
          (화면 표시와 이벤트 기록용). 무늬 없는 벽처럼 평평한 곳에서는
          Flow가 잡음을 키우므로, 바뀐 픽셀 위치에서만 읽는다.
        """
        cur = self._prepare(frame_bgr, roi)
        if self._prev is None or self._prev_roi != roi or self._prev.shape != cur.shape:
            self._prev, self._prev_roi = cur, roi
            self.last_flow = self.last_changed = self.last_dy = 0.0
            return 0.0
        changed_mask = cv2.absdiff(self._prev, cur) > DIFF_LEVEL
        changed = float(changed_mask.mean())
        if changed_mask.any():
            flow = cv2.calcOpticalFlowFarneback(self._prev, cur, None, 0.5, 2, 15, 2, 5, 1.1, 0)
            moved = flow[changed_mask]
            self.last_flow = float(np.linalg.norm(moved, axis=1).mean())
            self.last_dy = float(moved[:, 1].mean())  # +: 아래로, -: 위로
        else:
            self.last_flow = self.last_dy = 0.0
        self._prev = cur
        self.last_changed = changed
        return changed / CHANGED_RATIO
