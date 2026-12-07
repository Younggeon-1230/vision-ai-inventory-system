"""테스트용 합성 화면: 벽 앞 책상 위에 책이 쌓인 모습을 옆에서 본 장면."""

import numpy as np

FRAME_W, FRAME_H = 640, 480
TABLE_Y = 400  # 책상 윗면 (구역 아래쪽 경계)
ROI = dict(x=220, y=100, w=200, h=300)  # 높이 300px = 100%
BOOK_COLORS = [(40, 60, 170), (60, 140, 40), (150, 80, 30), (30, 30, 30), (120, 40, 120)]


def scene(stack_px: int, hand_x: int | None = None) -> np.ndarray:
    """stack_px: 책 더미 높이(px). hand_x: 손(살색 사각형) 위치."""
    img = np.full((FRAME_H, FRAME_W, 3), (225, 228, 230), np.uint8)  # 밝은 회색 벽
    img[TABLE_Y:] = (90, 120, 150)  # 책상
    book_h = 22
    y = TABLE_Y
    i = 0
    while y > TABLE_Y - stack_px:
        top = max(TABLE_Y - stack_px, y - book_h)
        img[top:y - 2, 250:390] = BOOK_COLORS[i % len(BOOK_COLORS)]
        img[y - 2:y, 250:390] = (245, 245, 240)  # 책 사이 종이 면
        y -= book_h
        i += 1
    if hand_x is not None:
        img[60:200, hand_x:hand_x + 70] = (120, 160, 210)
    return img


# 두 품목 구역 (왼쪽 A4 용지, 오른쪽 종이컵 상자)
ROI_LEFT = dict(x=40, y=100, w=200, h=300)
ROI_RIGHT = dict(x=400, y=100, w=200, h=300)


def _stack(img, x0, x1, stack_px, color_offset=0):
    book_h = 22
    y = TABLE_Y
    i = color_offset
    while y > TABLE_Y - stack_px:
        top = max(TABLE_Y - stack_px, y - book_h)
        img[top:y - 2, x0:x1] = BOOK_COLORS[i % len(BOOK_COLORS)]
        img[y - 2:y, x0:x1] = (245, 245, 240)
        y -= book_h
        i += 1


def two_stacks(left_px: int, right_px: int, hand_x: int | None = None) -> np.ndarray:
    img = np.full((FRAME_H, FRAME_W, 3), (225, 228, 230), np.uint8)
    img[TABLE_Y:] = (90, 120, 150)
    _stack(img, 70, 210, left_px)
    _stack(img, 430, 570, right_px, color_offset=2)
    if hand_x is not None:
        img[60:200, hand_x:hand_x + 70] = (120, 160, 210)
    return img


# 세워 꽂은 파일철 (왼쪽부터 꽂음). 구역 폭 400px = 100%
SHELF_ROI = dict(x=100, y=120, w=400, h=280)
BINDER_W = 40  # 파일철 하나 = 구역 폭의 10%


def binders(count: int, hand_x: int | None = None) -> np.ndarray:
    img = np.full((FRAME_H, FRAME_W, 3), (225, 228, 230), np.uint8)
    img[TABLE_Y:] = (90, 120, 150)  # 선반 면
    for i in range(count):
        x0 = SHELF_ROI["x"] + i * BINDER_W
        img[150:TABLE_Y, x0 : x0 + BINDER_W - 3] = BOOK_COLORS[i % len(BOOK_COLORS)]
    if hand_x is not None:
        img[60:200, hand_x:hand_x + 70] = (120, 160, 210)
    return img
