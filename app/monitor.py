"""재고 구역 감시 상태머신.

흐름
----
    대기(idle) ──움직임 감지──▶ 움직이는 중(moving) ──일정 시간 잠잠──▶ 실사(measuring)
        ▲                                                              │
        └──────────── 재고율 갱신, 증가/감소 기록, 부족 알림 ◀──────────┘

- 움직임은 Optical Flow로 구역 안에서만 본다 (가벼운 연산, 매 프레임).
- 무거운 세그멘터(SAM 3)는 움직임이 멈춘 뒤에만 한 번 실행한다.
- 손이 구역 안에서 움직이는 동안에는 측정하지 않는다.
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
from vision.geometry import Roi, compute_fill_level
from vision.motion import MotionDetector

log = logging.getLogger(__name__)


@dataclass
class MonitorSettings:
    motion_threshold: float = 1.0  # 이 값보다 크면 움직임으로 본다 (축소 해상도 px)
    still_frames: int = 4  # 이만큼 연속으로 잠잠하면 안정으로 본다 (약 0.1초 간격 → 0.4초)
    moving_frames: int = 2  # 이만큼 연속으로 움직여야 움직임 시작으로 본다
    change_tolerance: float = 3.0  # 이 값(%p) 이하의 변화는 "변화 없음"으로 본다
    restart_warmup_frames: int = 10  # 재시작 후 자동 비교 실사까지 기다릴 프레임 수


def settings_from_env() -> MonitorSettings:
    """환경변수로 감도를 조절한다. 예: VISION_STILL_FRAMES=3"""
    import os

    s = MonitorSettings()
    if os.environ.get("VISION_STILL_FRAMES"):
        s.still_frames = max(1, int(os.environ["VISION_STILL_FRAMES"]))
    if os.environ.get("VISION_MOVING_FRAMES"):
        s.moving_frames = max(1, int(os.environ["VISION_MOVING_FRAMES"]))
    return s


def alert_message(name: str, threshold: float) -> str:
    return f"{name}의 재고가 {threshold:g}% 미만입니다. 추가 보충이 필요합니다."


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
        self.motion = MotionDetector()
        self.session_started_at = now_iso()

        self._lock = threading.RLock()
        self._measure_lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_seq = 0
        self._processed_seq = 0

        self.zone: dict | None = None
        self.roi: Roi | None = None
        self.state = "no_zone"
        self.level: float | None = None
        self.top_y: int | None = None
        self.instances = 0
        self.alert_active = False
        self.last_motion = 0.0
        self.last_measured_at: str | None = None
        self.last_error: str | None = None
        self._moving_count = 0
        self._still_count = 0
        self.restart_compare: dict | None = None
        self._pending_restart_check: dict | None = None
        self._frames_since_start = 0

        self._restore_zone()

    # ------------------------------------------------------------------ zone
    def _restore_zone(self) -> None:
        zone = self.repo.active_zone()
        if not zone:
            return
        self._apply_zone(zone)
        if zone.get("bg_lab") and hasattr(self.segmenter, "set_calibration"):
            self.segmenter.set_calibration(zone["id"], json.loads(zone["bg_lab"]))
        prev = self.repo.last_measurement(zone["id"], before=self.session_started_at)
        if prev:
            self.level = prev["level"]
            self.alert_active = prev["level"] < zone["alert_threshold"]
            self._pending_restart_check = prev

    def _apply_zone(self, zone: dict) -> None:
        self.zone = zone
        self.roi = Roi(zone["x"], zone["y"], zone["w"], zone["h"])
        self.state = "idle"
        self.motion.reset()
        self._moving_count = self._still_count = 0

    def set_zone(self, name: str, prompt: str, x: int, y: int, w: int, h: int, alert_threshold: float) -> dict:
        frame = self.latest_frame()
        if frame is None:
            raise RuntimeError("카메라 화면이 아직 없습니다. 카메라를 켠 뒤 구역을 지정하세요.")
        roi = Roi(int(x), int(y), int(w), int(h)).clamp(frame.shape[1], frame.shape[0])
        if roi.w < 10 or roi.h < 10:
            raise ValueError("구역이 너무 작습니다. 조금 더 크게 드래그하세요.")

        zone_id = self.repo.create_zone(name, prompt, roi.x, roi.y, roi.w, roi.h, float(alert_threshold))
        if hasattr(self.segmenter, "calibrate"):
            self.segmenter.calibrate(zone_id, frame, roi)
            self.repo.save_bg_lab(zone_id, self.segmenter.get_calibration(zone_id))
        with self._lock:
            self._apply_zone(self.repo.active_zone())
            self.level = None
            self.alert_active = False
            self.restart_compare = None
            self._pending_restart_check = None
        self.repo.add_event(
            zone_id, "zone", f"'{name}' 구역 지정 ({roi.w}×{roi.h}px), 알림 기준 {alert_threshold:g}% 미만"
        )
        self.measure(source="init")
        return self.zone

    def update_threshold(self, threshold: float) -> None:
        if not self.zone:
            raise RuntimeError("구역이 없습니다.")
        self.repo.update_threshold(self.zone["id"], float(threshold))
        with self._lock:
            self.zone = self.repo.active_zone()
        self.repo.add_event(self.zone["id"], "setting", f"알림 기준을 {threshold:g}% 미만으로 변경")
        if self.level is not None:
            self._update_alert(self.level)

    # ----------------------------------------------------------------- frames
    def push_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._frame = frame_bgr
            self._frame_seq += 1

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame

    def step(self) -> bool:
        """새 프레임이 있으면 한 번 처리한다. 처리했으면 True."""
        with self._lock:
            if self._frame is None or self._frame_seq == self._processed_seq:
                return False
            frame, self._processed_seq = self._frame, self._frame_seq
            roi, state = self.roi, self.state
        if roi is None or state == "measuring":
            return True

        # 서버 재시작 직후: 카메라가 안정되면(몇 프레임 뒤) 한 번 자동 실사해 종료 시점과 비교한다.
        if self._pending_restart_check is not None:
            self._frames_since_start += 1
            if self._frames_since_start >= self.settings.restart_warmup_frames:
                self.measure(source="restart")
                return True

        motion = self.motion.update(frame, roi)
        s = self.settings
        should_measure = False
        with self._lock:
            self.last_motion = motion
            if motion > s.motion_threshold:
                self._moving_count += 1
                self._still_count = 0
                if self.state == "idle" and self._moving_count >= s.moving_frames:
                    self.state = "moving"
                    self.repo.add_event(self.zone["id"], "motion", "구역 안 움직임 감지 · 안정될 때까지 대기")
            else:
                self._still_count += 1
                self._moving_count = 0
                if self.state == "moving" and self._still_count >= s.still_frames:
                    should_measure = True
        if should_measure:
            self.measure(source="auto")
        return True

    # ---------------------------------------------------------------- measure
    def measure(self, source: str = "manual") -> dict:
        if not self.zone or self.roi is None:
            raise RuntimeError("구역이 없습니다.")
        frame = self.latest_frame()
        if frame is None:
            raise RuntimeError("카메라 화면이 없습니다.")
        if not self._measure_lock.acquire(blocking=False):
            raise RuntimeError("이미 실사 중입니다.")
        prev_state = self.state
        try:
            with self._lock:
                self.state = "measuring"
            zone, roi = self.zone, self.roi
            started = time.perf_counter()
            result = self.segmenter.segment(frame, roi, zone["prompt"], zone_id=zone["id"])
            level_res = compute_fill_level(result.mask, roi)
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            image_name = self._save_snapshot(frame, roi, level_res.top_y, level_res.level, result.mask)
            if result.instances == 0:
                # 아무것도 못 찾은 경우: 원본 화면을 남기고 점수를 기록해 원인을 확인할 수 있게 한다.
                raw_name = image_name.replace("m_", "raw_", 1)
                cv2.imwrite(str(self.snapshot_dir / raw_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                best = max(result.scores) if result.scores else None
                thr = getattr(self.segmenter, "score_threshold", None)
                detail = f"최고 점수 {best:.2f}" if best is not None else "후보 없음"
                if thr is not None:
                    detail += f" / 기준 {thr:.2f}"
                self.repo.add_event(zone["id"], "error", f"인식 0개 ({detail}) · 원본 {raw_name}")
            before = self.level
            after = level_res.level
            self.repo.add_measurement(
                zone["id"], after, result.instances, source, self.segmenter.name, image_name
            )
            with self._lock:
                self.level, self.top_y, self.instances = after, level_res.top_y, result.instances
                self.last_measured_at = now_iso()
                self.last_error = None
            self._record_change(before, after, source)
            self._update_alert(after)
            self._check_restart(after, image_name)
            log.info("실사 완료: %.1f%% (%s, %d ms)", after, source, elapsed_ms)
            return {"level": after, "instances": result.instances, "elapsed_ms": elapsed_ms, "image": image_name}
        except Exception as exc:
            with self._lock:
                self.last_error = f"{type(exc).__name__}: {exc}"
            self.repo.add_event(self.zone["id"], "error", f"실사 실패: {self.last_error}")
            raise
        finally:
            with self._lock:
                self.state = "idle" if prev_state != "no_zone" else "idle"
                self._moving_count = self._still_count = 0
            self.motion.reset()
            self._measure_lock.release()

    def _record_change(self, before: float | None, after: float, source: str) -> None:
        zid, name = self.zone["id"], self.zone["name"]
        if before is None:
            self.repo.add_event(zid, "measure", f"{name} 초기 실사: 재고 {after:.0f}%", None, after)
            return
        if source == "restart":  # 재시작 비교는 restart_diff 이벤트로 따로 남긴다
            return
        diff = after - before
        if diff > self.settings.change_tolerance:
            self.repo.add_event(zid, "increase", f"입고 감지: {before:.0f}% → {after:.0f}% (+{diff:.0f}%p)", before, after)
        elif diff < -self.settings.change_tolerance:
            self.repo.add_event(zid, "decrease", f"반출 감지: {before:.0f}% → {after:.0f}% ({diff:.0f}%p)", before, after)
        elif source != "auto":
            self.repo.add_event(zid, "measure", f"재실사: 재고 {after:.0f}% (변화 없음)", before, after)

    def _update_alert(self, level: float) -> None:
        threshold = float(self.zone["alert_threshold"])
        zid, name = self.zone["id"], self.zone["name"]
        if level < threshold and not self.alert_active:
            self.alert_active = True
            self.repo.add_event(zid, "alert", alert_message(name, threshold), None, level)
        elif level >= threshold and self.alert_active:
            self.alert_active = False
            self.repo.add_event(zid, "alert_cleared", f"{name} 재고 {level:.0f}% · 부족 알림 해제", None, level)

    def _check_restart(self, level: float, image_name: str | None) -> None:
        prev = self._pending_restart_check
        if not prev:
            return
        self._pending_restart_check = None
        diff = level - prev["level"]
        changed = abs(diff) > self.settings.change_tolerance
        self.restart_compare = {
            "changed": changed,
            "before": {"level": prev["level"], "image": prev["image_path"], "at": prev["created_at"]},
            "after": {"level": level, "image": image_name, "at": now_iso()},
            "diff": round(diff, 1),
        }
        if changed:
            self.repo.add_event(
                self.zone["id"],
                "restart_diff",
                f"서버가 꺼져 있던 동안 재고 변화: {prev['level']:.0f}% → {level:.0f}% ({diff:+.0f}%p)",
                prev["level"],
                level,
            )

    def _save_snapshot(
        self, frame: np.ndarray, roi: Roi, top_y: int | None, level: float, mask: np.ndarray | None = None
    ) -> str:
        img = frame.copy()
        if mask is not None and mask.any():
            region = img[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            tint = np.zeros_like(region)
            tint[:] = (200, 140, 60)
            region[mask] = cv2.addWeighted(region, 0.55, tint, 0.45, 0)[mask]
        cv2.rectangle(img, (roi.x, roi.y), (roi.x + roi.w, roi.y + roi.h), (138, 92, 43), 2)
        if top_y is not None:
            cv2.line(img, (roi.x, top_y), (roi.x + roi.w, top_y), (0, 165, 255), 2)
        cv2.putText(img, f"{level:.0f}%", (roi.x + 6, max(20, roi.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (138, 92, 43), 2)
        name = f"m_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        cv2.imwrite(str(self.snapshot_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return name

    def save_shutdown_snapshot(self) -> None:
        """서버 종료 직전의 화면과 재고율을 기록한다 (다음 실행 때 비교용)."""
        if not self.zone or self.roi is None or self.latest_frame() is None or self.level is None:
            return
        frame = self.latest_frame()
        name = self._save_snapshot(frame, self.roi, self.top_y, self.level)
        self.repo.add_measurement(self.zone["id"], self.level, self.instances, "shutdown", self.segmenter.name, name)
        self.repo.add_event(self.zone["id"], "shutdown", f"서버 종료 스냅샷 저장: 재고 {self.level:.0f}%")

    def dismiss_restart_compare(self) -> None:
        self.restart_compare = None

    # ----------------------------------------------------------------- status
    def status(self) -> dict:
        with self._lock:
            frame = self._frame
            zone = self.zone
            threshold = float(zone["alert_threshold"]) if zone else None
            return {
                "state": self.state,
                "frame_size": None if frame is None else [int(frame.shape[1]), int(frame.shape[0])],
                "zone": None
                if not zone
                else {k: zone[k] for k in ("id", "name", "prompt", "x", "y", "w", "h", "alert_threshold")},
                "level": self.level,
                "top_y": self.top_y,
                "instances": self.instances,
                "alert": {
                    "active": self.alert_active,
                    "message": alert_message(zone["name"], threshold) if zone and self.alert_active else None,
                },
                "motion": round(self.last_motion, 2),
                "flow": round(self.motion.last_flow, 2),
                "last_measured_at": self.last_measured_at,
                "last_error": self.last_error,
                "restart_compare": self.restart_compare,
                "pending_restart_check": bool(self._pending_restart_check),
            }
