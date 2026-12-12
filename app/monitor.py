"""재고 구역 감시 상태머신 (여러 구역).

흐름 (구역마다 따로)
-------------------
    대기(idle) ──움직임 감지──▶ 움직이는 중(moving) ──일정 시간 잠잠──▶ 실사(measuring)
        ▲                                                              │
        └──────────── 재고율 갱신, 입고/반출 기록, 부족 알림 ◀──────────┘

- 카메라 한 대의 화면에 품목별 구역을 여러 개 지정할 수 있다 (예: A4 용지, 복사용지 박스, 파일철).
- 구역마다 측정 방향이 있다: 쌓는 물건은 아래→위, 세워 꽂는 물건은 가로(왼→오 또는 오→왼).
- 움직임은 Optical Flow로 구역마다 따로 본다 (가벼운 연산, 매 프레임).
- 무거운 세그멘터(SAM 3)는 움직임이 멈춘 구역에만 한 번 실행한다.
- 손이 구역 안에서 움직이는 동안에는 그 구역을 측정하지 않는다.

장부-실사 비교 (WMS)
--------------------
- 구역에 최대 수량(capacity)을 넣으면 실사 수량 ≈ 재고율 × 최대 수량 으로 환산한다.
- 장부 수량은 사용자가 등록한 전표(입고·출고·설정·조정)로만 바뀐다.
  카메라가 감지한 입고·반출은 장부를 바꾸지 않는다. 그래야 둘을 비교해 불일치를 찾을 수 있다.
- 차이가 허용 오차를 넘으면 곧바로 경고하지 않고 "확인 중"으로 두었다가,
  유예 시간이 지나도 그대로면 불일치로 알린다 (전표와 실물 이동 사이의 시간차를 흡수).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from database.repository import Repository, now_iso
from vision.autodetect import build_candidates
from vision.geometry import DIRECTIONS, Roi, compute_fill_level
from vision.motion import MotionDetector

from .catalog import CATALOG

log = logging.getLogger(__name__)


@dataclass
class MonitorSettings:
    motion_threshold: float = 1.0  # 이 값보다 크면 움직임으로 본다
    still_frames: int = 4  # 이만큼 연속으로 잠잠하면 안정으로 본다 (약 0.1초 간격 → 0.4초)
    moving_frames: int = 2  # 이만큼 연속으로 움직여야 움직임 시작으로 본다
    change_tolerance: float = 3.0  # 이 값(%p) 이하의 변화는 "변화 없음"으로 본다
    restart_warmup_frames: int = 10  # 재시작 후 자동 비교 실사까지 기다릴 프레임 수
    max_zones: int = 6  # 한 화면에 둘 수 있는 구역 수
    mismatch_grace_sec: float = 60.0  # 장부-실사 차이가 이 시간 넘게 이어지면 불일치로 알린다


def settings_from_env() -> MonitorSettings:
    """환경변수로 감도를 조절한다. 예: VISION_STILL_FRAMES=3"""
    import os

    s = MonitorSettings()
    if os.environ.get("VISION_STILL_FRAMES"):
        s.still_frames = max(1, int(os.environ["VISION_STILL_FRAMES"]))
    if os.environ.get("VISION_MOVING_FRAMES"):
        s.moving_frames = max(1, int(os.environ["VISION_MOVING_FRAMES"]))
    if os.environ.get("VISION_MISMATCH_GRACE"):
        s.mismatch_grace_sec = max(0.0, float(os.environ["VISION_MISMATCH_GRACE"]))
    return s


LEDGER_KINDS = {"in": "입고", "out": "출고", "set": "장부 설정", "adjust": "재고 조정"}
MISMATCH_CAUSE = {
    "txn": "전표 처리 후 실물 재고 변화 미확인",
    "loss": "원인 추정: 미등록 반출",
    "gain": "원인 추정: 미등록 입고",
}


def alert_message(name: str, threshold: float) -> str:
    return f"{name}의 재고가 {threshold:g}% 미만입니다. 추가 보충이 필요합니다."


class ZoneRuntime:
    """구역 하나의 실시간 상태."""

    def __init__(self, zone: dict) -> None:
        self.zone = zone
        self.roi = Roi(zone["x"], zone["y"], zone["w"], zone["h"])
        self.motion = MotionDetector()
        self.state = "idle"
        self.level: float | None = None
        self.top_y: int | None = None
        self.edge_x: int | None = None
        self.instances = 0
        self.alert_active = False
        self.last_motion = 0.0
        self.last_measured_at: str | None = None
        self.last_error: str | None = None
        self.moving_count = 0
        self.still_count = 0
        self.pending_restart: dict | None = None
        self.frames_since_start = 0
        self.restart_compare: dict | None = None
        # 장부-실사 비교 상태
        self.ledger_checked = False  # 이번 실행에서 실사 후 한 번이라도 비교했는가
        self.mismatch_since: float | None = None  # 차이가 생긴 시각 (time.monotonic)
        self.mismatch_cause: str | None = None  # txn / loss / gain
        self.mismatch_active = False  # 불일치 경고 중

    @property
    def id(self) -> int:
        return int(self.zone["id"])

    @property
    def name(self) -> str:
        return self.zone["name"]

    @property
    def direction(self) -> str:
        return self.zone.get("direction") or "up"

    @property
    def threshold(self) -> float:
        return float(self.zone["alert_threshold"])

    @property
    def capacity(self) -> int | None:
        cap = self.zone.get("capacity")
        return int(cap) if cap else None

    @property
    def book_qty(self) -> int | None:
        qty = self.zone.get("book_qty")
        return None if qty is None else int(qty)

    @property
    def tolerance(self) -> int:
        tol = self.zone.get("tolerance")
        return 1 if tol is None else int(tol)

    @property
    def observed_qty(self) -> int | None:
        """실사 수량(근사) = 재고율 × 최대 수량."""
        if self.capacity is None or self.level is None:
            return None
        return int(round(self.level / 100.0 * self.capacity))

    def ledger_diff(self) -> int | None:
        if self.book_qty is None or self.observed_qty is None:
            return None
        return self.observed_qty - self.book_qty

    def ledger_state(self) -> str:
        if self.capacity is None:
            return "off"  # 장부 비교를 쓰지 않는 구역
        if self.book_qty is None:
            return "unset"
        if not self.ledger_checked:
            return "waiting"
        if self.mismatch_active:
            return "mismatch"
        if self.mismatch_since is not None:
            return "pending"
        return "match"

    def mismatch_message(self, with_name: bool = True) -> str | None:
        diff = self.ledger_diff()
        if diff is None or self.mismatch_cause is None:
            return None
        text = (
            f"장부-실사 불일치: 장부 {self.book_qty}개 · 실사 약 {self.observed_qty}개 "
            f"({diff:+d}개) · {MISMATCH_CAUSE[self.mismatch_cause]}"
        )
        return f"{self.name} {text}" if with_name else text

    def reset_motion(self) -> None:
        self.motion.reset()
        self.moving_count = self.still_count = 0

    def to_status(self) -> dict:
        data = {k: self.zone[k] for k in ("id", "name", "prompt", "x", "y", "w", "h", "alert_threshold")}
        data.update(
            direction=self.direction,
            edge_x=self.edge_x,
            state=self.state,
            level=self.level,
            top_y=self.top_y,
            instances=self.instances,
            alert_active=self.alert_active,
            alert_message=alert_message(self.name, self.threshold) if self.alert_active else None,
            motion=round(self.last_motion, 2),
            flow=round(self.motion.last_flow, 2),
            last_measured_at=self.last_measured_at,
            last_error=self.last_error,
            pending_restart_check=bool(self.pending_restart),
            capacity=self.capacity,
            tolerance=self.tolerance,
            ledger={
                "state": self.ledger_state(),
                "book_qty": self.book_qty,
                "observed_qty": self.observed_qty,
                "diff": self.ledger_diff(),
                "cause": self.mismatch_cause if self.mismatch_since is not None else None,
                "message": self.mismatch_message() if self.mismatch_active else None,
                "pending_sec": None
                if self.mismatch_since is None or self.mismatch_active
                else round(time.monotonic() - self.mismatch_since, 1),
            },
        )
        return data


class ZoneMonitor:
    def __init__(
        self,
        repo: Repository,
        segmenter,
        snapshot_dir: Path,
        settings: MonitorSettings | None = None,
    ) -> None:
        self.repo = repo
        self.segmenter = segmenter
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings or MonitorSettings()
        self.session_started_at = now_iso()

        self._lock = threading.RLock()
        self._measure_lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_seq = 0
        self._processed_seq = 0
        self.zones: dict[int, ZoneRuntime] = {}

        self.restore_zones()

    # ------------------------------------------------------------------ zones
    def restore_zones(self) -> None:
        """DB에 저장된 구역을 다시 불러온다 (서버 재시작, 세그멘터 교체 때)."""
        zones: dict[int, ZoneRuntime] = {}
        for zone in self.repo.active_zones():
            rt = ZoneRuntime(zone)
            if zone.get("bg_lab") and hasattr(self.segmenter, "set_calibration"):
                self.segmenter.set_calibration(rt.id, json.loads(zone["bg_lab"]))
            prev = self.repo.last_measurement(rt.id, before=self.session_started_at)
            if prev:
                rt.level = prev["level"]
                rt.alert_active = prev["level"] < rt.threshold
                rt.pending_restart = prev
            zones[rt.id] = rt
        with self._lock:
            self.zones = zones

    def _zone_list(self) -> list[ZoneRuntime]:
        with self._lock:
            return list(self.zones.values())

    def get_zone(self, zone_id: int) -> ZoneRuntime:
        with self._lock:
            rt = self.zones.get(int(zone_id))
        if rt is None:
            raise KeyError(f"구역 {zone_id}을(를) 찾을 수 없습니다.")
        return rt

    def add_zone(
        self,
        name: str,
        prompt: str,
        x: int,
        y: int,
        w: int,
        h: int,
        alert_threshold: float,
        direction: str = "up",
        capacity: int | None = None,
        tolerance: int = 1,
    ) -> dict:
        capacity, tolerance = self._check_ledger_settings(capacity, tolerance)
        if direction not in DIRECTIONS:
            raise ValueError("측정 방향은 up(쌓기), right·left(꽂기) 중 하나여야 합니다.")
        if len(self.zones) >= self.settings.max_zones:
            raise ValueError(f"구역은 최대 {self.settings.max_zones}개까지 지정할 수 있습니다.")
        frame = self.latest_frame()
        if frame is None:
            raise RuntimeError("카메라 화면이 아직 없습니다. 카메라를 켠 뒤 구역을 지정하세요.")
        roi = Roi(int(x), int(y), int(w), int(h)).clamp(frame.shape[1], frame.shape[0])
        if roi.w < 10 or roi.h < 10:
            raise ValueError("구역이 너무 작습니다. 조금 더 크게 드래그하세요.")
        name = name.strip() or "품목"
        if any(z.name == name for z in self._zone_list()):
            raise ValueError(f"'{name}' 구역이 이미 있습니다. 다른 이름을 쓰세요.")

        zone_id = self.repo.create_zone(
            name, prompt, roi.x, roi.y, roi.w, roi.h, float(alert_threshold), direction, capacity, tolerance
        )
        if hasattr(self.segmenter, "calibrate"):
            self.segmenter.calibrate(zone_id, frame, roi, direction=direction)
            self.repo.save_bg_lab(zone_id, self.segmenter.get_calibration(zone_id))
        rt = ZoneRuntime(self.repo.zone(zone_id))
        with self._lock:
            self.zones[zone_id] = rt
        how = "쌓기 (아래→위)" if direction == "up" else "꽂기 (왼쪽→오른쪽)" if direction == "right" else "꽂기 (오른쪽→왼쪽)"
        self.repo.add_event(
            zone_id,
            "zone",
            f"구역 지정 ({roi.w}×{roi.h}px) · {how} · 프롬프트 \"{prompt}\" · 알림 기준 {alert_threshold:g}% 미만"
            + (f" · 최대 {capacity}개" if capacity else ""),
        )
        self.measure(zone_id, source="init")
        return rt.to_status()

    def auto_detect(self, fills: dict | None = None) -> dict:
        """최신 화면 전체에서 비품 목록의 품목을 찾아 구역 후보를 만든다 (SAM 3 전용). 구역은 만들지 않는다."""
        if not hasattr(self.segmenter, "detect"):
            raise RuntimeError("자동 인식은 SAM 3 모드에서만 쓸 수 있습니다.")
        frame = self.latest_frame()
        if frame is None:
            raise RuntimeError("카메라 화면이 아직 없습니다. 카메라를 켜거나 동영상을 불러오세요.")
        started = time.perf_counter()
        prompts = list(dict.fromkeys(item["prompt"] for item in CATALOG))
        detections = self.segmenter.detect(frame, prompts)
        existing = [z.name for z in self._zone_list()]
        candidates = build_candidates(detections, CATALOG, frame.shape[1], frame.shape[0], existing, fills=fills)
        return {"candidates": candidates, "elapsed_ms": int((time.perf_counter() - started) * 1000)}

    def relocate_zone(self, zone_id: int, x: int, y: int, w: int, h: int) -> dict:
        """카메라가 움직였을 때 구역 위치만 다시 잡는다. 이름·프롬프트·알림 기준·기록은 그대로 둔다."""
        rt = self.get_zone(zone_id)
        frame = self.latest_frame()
        if frame is None:
            raise RuntimeError("카메라 화면이 없습니다.")
        roi = Roi(int(x), int(y), int(w), int(h)).clamp(frame.shape[1], frame.shape[0])
        if roi.w < 10 or roi.h < 10:
            raise ValueError("구역이 너무 작습니다. 조금 더 크게 드래그하세요.")
        self.repo.update_zone_rect(rt.id, roi.x, roi.y, roi.w, roi.h)
        if hasattr(self.segmenter, "calibrate"):
            self.segmenter.calibrate(rt.id, frame, roi, direction=rt.direction)
            self.repo.save_bg_lab(rt.id, self.segmenter.get_calibration(rt.id))
        with self._lock:
            rt.zone = self.repo.zone(rt.id)
            rt.roi = roi
            rt.top_y = rt.edge_x = None
            rt.pending_restart = None
            rt.reset_motion()
        self.repo.add_event(rt.id, "zone", f"구역 위치 재설정 ({roi.w}×{roi.h}px)")
        self.measure(rt.id, source="relocate")
        return rt.to_status()

    # ----------------------------------------------------------------- ledger
    @staticmethod
    def _check_ledger_settings(capacity, tolerance) -> tuple[int | None, int]:
        capacity = None if capacity in (None, "", 0, "0") else int(capacity)
        if capacity is not None and not 1 <= capacity <= 999:
            raise ValueError("최대 수량은 1~999개 사이여야 합니다.")
        tolerance = 1 if tolerance in (None, "") else int(tolerance)
        if not 0 <= tolerance <= 99:
            raise ValueError("허용 오차는 0~99개 사이여야 합니다.")
        return capacity, tolerance

    def update_ledger_settings(self, zone_id: int, capacity, tolerance) -> None:
        rt = self.get_zone(zone_id)
        capacity, tolerance = self._check_ledger_settings(capacity, tolerance)
        self.repo.update_ledger_settings(rt.id, capacity, tolerance)
        with self._lock:
            rt.zone = self.repo.zone(rt.id)
        text = f"최대 {capacity}개 · 허용 오차 ±{tolerance}개" if capacity else "장부 비교 끔"
        self.repo.add_event(rt.id, "setting", f"장부 설정 변경: {text}")
        self._evaluate_ledger(rt, trigger="setting")

    def start_ledger(self, zone_id: int, capacity, book_qty, tolerance=1) -> dict:
        """장부를 켠다(지연 초기화): 최대 수량·허용 오차를 저장하고 기초 재고("open" 전표)를 기록한다."""
        rt = self.get_zone(zone_id)
        try:
            capacity = int(capacity)
            book_qty = int(book_qty)
            tolerance = 1 if tolerance in (None, "") else int(tolerance)
        except (TypeError, ValueError):
            raise ValueError("최대 수량·장부 수량·허용 오차는 정수여야 합니다.") from None
        if not 1 <= capacity <= 999:
            raise ValueError("최대 수량은 1~999개 사이여야 합니다.")
        if book_qty < 0:
            raise ValueError("장부 수량은 0 이상이어야 합니다.")
        if not 0 <= tolerance <= 99:
            raise ValueError("허용 오차는 0~99개 사이여야 합니다.")
        before = rt.book_qty if rt.capacity is not None else None
        self.repo.update_ledger_settings(rt.id, capacity, tolerance)
        self.repo.add_transaction(rt.id, "open", book_qty, before, book_qty, "기초 재고")
        self.repo.update_book_qty(rt.id, book_qty)
        with self._lock:
            rt.zone = self.repo.zone(rt.id)
        obs = rt.observed_qty
        text = f"장부 시작 · 최대 {capacity}개 · 기초 재고 {book_qty}개"
        if obs is not None:
            text += f" (실사 약 {obs}개)"
        self.repo.add_event(rt.id, "ledger", text, before, book_qty)
        self._evaluate_ledger(rt, trigger="setting")
        return rt.to_status()

    def ledger(self, zone_id: int, kind: str, qty: int | None = None, memo: str = "") -> dict:
        """장부 전표를 등록한다. 장부 수량은 오직 여기서만 바뀐다.

        - in / out : 입고·출고 전표 (qty ≥ 1)
        - set      : 장부 수량을 직접 입력 (qty ≥ 0)
        - adjust   : 재고 조정 = 장부를 현재 실사 수량으로 맞춤 (장부가 없을 때는 "실사값으로 시작")
        """
        rt = self.get_zone(zone_id)
        if kind not in LEDGER_KINDS:
            raise ValueError("전표 종류는 in / out / set / adjust 중 하나여야 합니다.")
        if rt.capacity is None:
            raise ValueError("장부가 꺼져 있습니다. 카드의 [장부 시작]으로 최대 수량과 기초 재고를 먼저 입력하세요.")
        before = rt.book_qty
        if kind == "adjust":
            if rt.observed_qty is None:
                raise RuntimeError("아직 실사 결과가 없습니다. 실사 후 다시 시도하세요.")
            after = qty = rt.observed_qty
        else:
            if qty in (None, ""):
                raise ValueError("수량이 필요합니다.")
            try:
                qty = int(qty)
            except (TypeError, ValueError):
                raise ValueError("수량은 정수여야 합니다.") from None
            if kind == "set":
                if qty < 0:
                    raise ValueError("장부 수량은 0 이상이어야 합니다.")
                after = qty
            else:
                if qty < 1:
                    raise ValueError("전표 수량은 1개 이상이어야 합니다.")
                if before is None:
                    raise ValueError("장부가 아직 없습니다. 먼저 [장부 시작]을 누르세요.")
                after = before + qty if kind == "in" else before - qty
                if after < 0:
                    raise ValueError(f"장부 수량({before}개)보다 많이 출고할 수 없습니다.")

        self.repo.add_transaction(rt.id, kind, qty, before, after, memo)
        self.repo.update_book_qty(rt.id, after)
        with self._lock:
            rt.zone = self.repo.zone(rt.id)
        if kind in ("in", "out"):
            sign = "+" if kind == "in" else "−"
            text = f"{LEDGER_KINDS[kind]} 전표 {sign}{qty}개 · 장부 {before} → {after}개"
        elif kind == "adjust":
            text = f"재고 조정: 장부 {before} → {after}개 (실사 기준)" if before is not None else f"실사 수량으로 장부 시작: {after}개"
        else:
            text = f"장부 수량 설정: {before if before is not None else '없음'} → {after}개"
        if memo:
            text += f" · {memo}"
        self.repo.add_event(rt.id, "ledger", text, before, after)
        # 입고·출고 전표는 실물이 옮겨질 때까지 시간차가 있다 → 원인을 "전표 후 미확인"으로 둔다
        self._evaluate_ledger(rt, trigger="txn" if kind in ("in", "out") else "setting")
        return rt.to_status()

    def _evaluate_ledger(self, rt: ZoneRuntime, trigger: str) -> None:
        """장부와 실사 수량을 비교한다. trigger: measure / txn / setting"""
        if trigger == "measure":
            rt.ledger_checked = True
        diff = rt.ledger_diff()
        if diff is None or abs(diff) <= rt.tolerance:
            was_active = rt.mismatch_active
            rt.mismatch_since = rt.mismatch_cause = None
            rt.mismatch_active = False
            if was_active:
                if diff is None:
                    self.repo.add_event(rt.id, "mismatch_cleared", "장부 비교 해제")
                else:
                    self.repo.add_event(
                        rt.id,
                        "mismatch_cleared",
                        f"장부-실사 일치: 장부 {rt.book_qty}개 · 실사 약 {rt.observed_qty}개",
                        rt.book_qty,
                        rt.observed_qty,
                    )
            return
        if not rt.ledger_checked:
            return  # 이번 실행에서 아직 실사하지 않았다 (재시작 직후 등)
        if rt.mismatch_since is None:
            rt.mismatch_since = time.monotonic()
            rt.mismatch_cause = "txn" if trigger == "txn" else ("loss" if diff < 0 else "gain")
        elif trigger == "txn":
            rt.mismatch_cause = "txn"
        elif not rt.mismatch_active and rt.mismatch_cause != "txn":
            rt.mismatch_cause = "loss" if diff < 0 else "gain"
        self._tick_ledger(rt)

    def _tick_ledger(self, rt: ZoneRuntime) -> None:
        if rt.mismatch_since is None or rt.mismatch_active:
            return
        if time.monotonic() - rt.mismatch_since >= self.settings.mismatch_grace_sec:
            rt.mismatch_active = True
            # 로그에는 구역 이름이 따로 붙으므로 메시지에서는 뺀다
            self.repo.add_event(rt.id, "mismatch", rt.mismatch_message(with_name=False), rt.book_qty, rt.observed_qty)

    def tick(self) -> None:
        """시간이 지나야 바뀌는 상태(불일치 유예)를 갱신한다. 작업 스레드가 수시로 부른다."""
        for rt in self._zone_list():
            self._tick_ledger(rt)

    def remove_all_zones(self) -> int:
        ids = [rt.id for rt in self._zone_list()]
        for zid in ids:
            self.remove_zone(zid)
        return len(ids)

    def remove_zone(self, zone_id: int) -> None:
        rt = self.get_zone(zone_id)
        self.repo.deactivate_zone(rt.id)
        with self._lock:
            self.zones.pop(rt.id, None)
        self.repo.add_event(rt.id, "zone_removed", "구역 삭제")

    def update_threshold(self, zone_id: int, threshold: float) -> None:
        rt = self.get_zone(zone_id)
        self.repo.update_threshold(rt.id, float(threshold))
        with self._lock:
            rt.zone = self.repo.zone(rt.id)
        self.repo.add_event(rt.id, "setting", f"알림 기준을 {threshold:g}% 미만으로 변경")
        if rt.level is not None:
            self._update_alert(rt, rt.level)

    # ----------------------------------------------------------------- frames
    def push_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._frame = frame_bgr
            self._frame_seq += 1

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame

    def step(self) -> bool:
        """새 프레임이 있으면 한 번 처리한다. 처리했으면 True."""
        self.tick()
        with self._lock:
            if self._frame is None or self._frame_seq == self._processed_seq:
                return False
            frame, self._processed_seq = self._frame, self._frame_seq
        s = self.settings
        to_measure: list[int] = []
        restart_ids: list[int] = []

        for rt in self._zone_list():
            if rt.state == "measuring":
                continue
            # 서버 재시작 직후: 카메라가 안정되면(몇 프레임 뒤) 한 번 자동 실사해 종료 시점과 비교한다.
            if rt.pending_restart is not None:
                rt.frames_since_start += 1
                if rt.frames_since_start >= s.restart_warmup_frames:
                    restart_ids.append(rt.id)
                continue

            motion = rt.motion.update(frame, rt.roi)
            with self._lock:
                rt.last_motion = motion
                if motion > s.motion_threshold:
                    rt.moving_count += 1
                    rt.still_count = 0
                    if rt.state == "idle" and rt.moving_count >= s.moving_frames:
                        rt.state = "moving"
                        self.repo.add_event(rt.id, "motion", "구역 안 움직임 감지 · 안정될 때까지 대기")
                else:
                    rt.still_count += 1
                    rt.moving_count = 0
                    if rt.state == "moving" and rt.still_count >= s.still_frames:
                        to_measure.append(rt.id)

        if restart_ids:
            self.measure(restart_ids, source="restart")
        if to_measure:
            self.measure(to_measure, source="auto")
        return True

    # ---------------------------------------------------------------- measure
    def measure(self, zone_ids: int | list[int] | None = None, source: str = "manual") -> list[dict]:
        """구역을 실사한다. zone_ids가 없으면 모든 구역."""
        if zone_ids is None:
            targets = self._zone_list()
        else:
            ids = [zone_ids] if isinstance(zone_ids, int) else list(zone_ids)
            targets = [self.get_zone(i) for i in ids]
        if not targets:
            raise RuntimeError("구역이 없습니다. 먼저 구역을 추가하세요.")
        frame = self.latest_frame()
        if frame is None:
            raise RuntimeError("카메라 화면이 없습니다.")
        if not self._measure_lock.acquire(blocking=False):
            raise RuntimeError("이미 실사 중입니다.")
        try:
            with self._lock:
                for rt in targets:
                    rt.state = "measuring"
            results = []
            for rt in targets:
                try:
                    results.append(self._measure_one(rt, frame, source))
                except Exception as exc:
                    with self._lock:
                        rt.last_error = f"{type(exc).__name__}: {exc}"
                    self.repo.add_event(rt.id, "error", f"실사 실패: {rt.last_error}")
                    if len(targets) == 1:
                        raise
            return results
        finally:
            with self._lock:
                for rt in targets:
                    rt.state = "idle"
                    rt.reset_motion()
            self._measure_lock.release()

    def _measure_one(self, rt: ZoneRuntime, frame: np.ndarray, source: str) -> dict:
        zone, roi = rt.zone, rt.roi
        started = time.perf_counter()
        prev_level = rt.level  # 이번 측정 전 재고율 (빈 구역의 "인식 0개"를 오류로 남기지 않기 위해)
        result = self.segmenter.segment(frame, roi, zone["prompt"], zone_id=rt.id, direction=rt.direction)
        level_res = compute_fill_level(result.mask, roi, direction=rt.direction)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        image_name = self._save_snapshot(frame, rt, level_res.top_y, level_res.level, result.mask, level_res.edge_x)
        if result.instances == 0 and prev_level is not None and prev_level > 0:
            # 있던 물건이 갑자기 안 보이는 경우: 원본 화면을 남기고 점수를 기록해 원인을 확인할 수 있게 한다.
            # (처음 실사이거나 원래 0%인 빈 구역은 정상이므로 남기지 않는다)
            raw_name = image_name.replace("m_", "raw_", 1)
            cv2.imwrite(str(self.snapshot_dir / raw_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            best = max(result.scores) if result.scores else None
            thr = getattr(self.segmenter, "score_threshold", None)
            detail = f"최고 점수 {best:.2f}" if best is not None else "후보 없음"
            if thr is not None:
                detail += f" / 기준 {thr:.2f}"
            self.repo.add_event(rt.id, "diagnostic", f"인식 0개 ({detail}) · 원본 {raw_name}")

        before, after = rt.level, level_res.level
        self.repo.add_measurement(rt.id, after, result.instances, source, self.segmenter.name, image_name)
        with self._lock:
            rt.level, rt.top_y, rt.edge_x, rt.instances = after, level_res.top_y, level_res.edge_x, result.instances
            rt.last_measured_at = now_iso()
            rt.last_error = None
        self._record_change(rt, before, after, source)
        self._update_alert(rt, after)
        self._evaluate_ledger(rt, trigger="measure")
        self._check_restart(rt, after, image_name)
        log.info("실사 완료: %s %.1f%% (%s, %d ms)", rt.name, after, source, elapsed_ms)
        return {
            "zone_id": rt.id,
            "name": rt.name,
            "level": after,
            "instances": result.instances,
            "observed_qty": rt.observed_qty,
            "elapsed_ms": elapsed_ms,
            "image": image_name,
        }

    def _record_change(self, rt: ZoneRuntime, before: float | None, after: float, source: str) -> None:
        if before is None:
            text = "초기 실사: 재고 없음" if after <= 0 else f"초기 실사: 재고 {after:.0f}%"
            self.repo.add_event(rt.id, "measure", text, None, after)
            return
        if source == "restart":  # 재시작 비교는 restart_diff 이벤트로 따로 남긴다
            return
        if source == "relocate":  # 위치를 바꾼 것이지 재고가 드나든 것이 아니다
            self.repo.add_event(rt.id, "measure", f"위치 재설정 후 실사: 재고 {after:.0f}%", before, after)
            return
        diff = after - before
        if diff > self.settings.change_tolerance:
            self.repo.add_event(rt.id, "increase", f"입고 감지: {before:.0f}% → {after:.0f}% (+{diff:.0f}%p)", before, after)
        elif diff < -self.settings.change_tolerance:
            self.repo.add_event(rt.id, "decrease", f"반출 감지: {before:.0f}% → {after:.0f}% ({diff:.0f}%p)", before, after)
        elif source != "auto":
            self.repo.add_event(rt.id, "measure", f"재실사: 재고 {after:.0f}% (변화 없음)", before, after)

    def _update_alert(self, rt: ZoneRuntime, level: float) -> None:
        if level < rt.threshold and not rt.alert_active:
            rt.alert_active = True
            self.repo.add_event(rt.id, "alert", alert_message(rt.name, rt.threshold), None, level)
        elif level >= rt.threshold and rt.alert_active:
            rt.alert_active = False
            self.repo.add_event(rt.id, "alert_cleared", f"재고 {level:.0f}% · 부족 알림 해제", None, level)

    def _check_restart(self, rt: ZoneRuntime, level: float, image_name: str | None) -> None:
        prev = rt.pending_restart
        if not prev:
            return
        rt.pending_restart = None
        diff = level - prev["level"]
        changed = abs(diff) > self.settings.change_tolerance
        rt.restart_compare = {
            "zone_id": rt.id,
            "name": rt.name,
            "changed": changed,
            "before": {"level": prev["level"], "image": prev["image_path"], "at": prev["created_at"]},
            "after": {"level": level, "image": image_name, "at": now_iso()},
            "diff": round(diff, 1),
        }
        if changed:
            self.repo.add_event(
                rt.id,
                "restart_diff",
                f"서버가 꺼져 있던 동안 재고 변화: {prev['level']:.0f}% → {level:.0f}% ({diff:+.0f}%p)",
                prev["level"],
                level,
            )

    def _save_snapshot(
        self,
        frame: np.ndarray,
        rt: ZoneRuntime,
        top_y: int | None,
        level: float,
        mask: np.ndarray | None = None,
        edge_x: int | None = None,
    ) -> str:
        roi = rt.roi
        img = frame.copy()
        if mask is not None and mask.any():
            region = img[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            tint = np.zeros_like(region)
            tint[:] = (200, 140, 60)
            region[mask] = cv2.addWeighted(region, 0.55, tint, 0.45, 0)[mask]
        cv2.rectangle(img, (roi.x, roi.y), (roi.x + roi.w, roi.y + roi.h), (138, 92, 43), 2)
        if top_y is not None:
            cv2.line(img, (roi.x, top_y), (roi.x + roi.w, top_y), (0, 165, 255), 2)
        if edge_x is not None:
            cv2.line(img, (edge_x, roi.y), (edge_x, roi.y + roi.h), (0, 165, 255), 2)
        cv2.putText(img, f"{level:.0f}%", (roi.x + 6, max(20, roi.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (138, 92, 43), 2)
        name = f"m_{rt.id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        cv2.imwrite(str(self.snapshot_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return name

    def save_shutdown_snapshot(self) -> None:
        """서버 종료 직전의 화면과 재고율을 구역마다 기록한다 (다음 실행 때 비교용)."""
        frame = self.latest_frame()
        if frame is None:
            return
        for rt in self._zone_list():
            if rt.level is None:
                continue
            name = self._save_snapshot(frame, rt, rt.top_y, rt.level, edge_x=rt.edge_x)
            self.repo.add_measurement(rt.id, rt.level, rt.instances, "shutdown", self.segmenter.name, name)
            self.repo.add_event(rt.id, "shutdown", f"서버 종료 스냅샷 저장: 재고 {rt.level:.0f}%")

    def dismiss_restart_compare(self) -> None:
        for rt in self._zone_list():
            rt.restart_compare = None

    # ----------------------------------------------------------------- status
    def overall_state(self) -> str:
        states = {rt.state for rt in self._zone_list()}
        if not states:
            return "no_zone"
        for s in ("measuring", "moving"):
            if s in states:
                return s
        return "idle"

    def status(self) -> dict:
        with self._lock:
            frame = self._frame
            zones = [rt.to_status() for rt in self.zones.values()]
            compares = [rt.restart_compare for rt in self.zones.values() if rt.restart_compare]
        return {
            "state": self.overall_state(),
            "frame_size": None if frame is None else [int(frame.shape[1]), int(frame.shape[0])],
            "zones": zones,
            "alerts": [{"zone_id": z["id"], "message": z["alert_message"]} for z in zones if z["alert_active"]],
            "mismatches": [
                {"zone_id": z["id"], "message": z["ledger"]["message"]} for z in zones if z["ledger"]["state"] == "mismatch"
            ],
            "restart_compare": [c for c in compares if c["changed"]],
            "max_zones": self.settings.max_zones,
            "mismatch_grace_sec": self.settings.mismatch_grace_sec,
        }
