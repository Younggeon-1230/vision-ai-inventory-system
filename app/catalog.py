"""비품 목록 (품목 마스터). 자동 품목 인식과 구역 추가 폼의 프리셋이 함께 쓴다.

direction: up = 쌓기(아래→위), right = 꽂기(왼쪽부터), left = 꽂기(오른쪽부터)
threshold: 알림 기준 (% 미만)
priority: 자동 인식에서 겹칠 때 클수록 우선 (구체적인 품목 > book·box·binder 같은 일반 품목)
"""

from __future__ import annotations

CATALOG: list[dict] = [
    {"name": "A4 용지", "prompt": "book", "direction": "up", "threshold": 25, "priority": 1},
    {"name": "노트", "prompt": "spiral binding", "direction": "right", "threshold": 25, "priority": 2},
    {"name": "딱풀", "prompt": "glue stick", "direction": "right", "threshold": 30, "priority": 2},
    {"name": "종이컵", "prompt": "paper cup", "direction": "up", "threshold": 25, "priority": 2},
    {"name": "복사용지 박스", "prompt": "box", "direction": "up", "threshold": 25, "priority": 1},
    {"name": "파일철", "prompt": "binder", "direction": "right", "threshold": 25, "priority": 1},
]
