"""Flask 앱 생성."""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from database.repository import Repository
from vision.segmenters import BackgroundSegmenter, create_segmenter

from .monitor import ZoneMonitor, settings_from_env

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent


class SegmenterHolder:
    """세그멘터 준비 상태를 관리한다. SAM 3 로드에 실패하면 배경차이 방식으로 바꿀 수 있다."""

    def __init__(self, kind: str, fallback: bool) -> None:
        self.requested = kind
        self.fallback = fallback
        self.status = "ready"
        self.error: str | None = None
        self.segmenter = create_segmenter(kind)


def create_app(config: dict | None = None) -> Flask:
    config = config or {}
    data_dir = Path(config.get("DATA_DIR") or os.environ.get("DATA_DIR") or ROOT / "runtime")
    data_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = data_dir / "snapshots"
    kind = config.get("SEGMENTER") or os.environ.get("VISION_SEGMENTER", "background")
    fallback = str(config.get("FALLBACK", os.environ.get("VISION_FALLBACK", "1"))) not in ("0", "false", "False")
    start_worker = config.get("START_WORKER", True)

    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    repo = Repository(data_dir / "inventory.db")
    holder = SegmenterHolder(kind, fallback)
    monitor = ZoneMonitor(repo, holder.segmenter, snapshot_dir, config.get("SETTINGS") or settings_from_env())
    app.extensions["monitor"] = monitor
    app.extensions["repo"] = repo

    def use_fallback(reason: str) -> None:
        holder.error = reason
        if holder.fallback:
            log.warning("SAM 3를 쓸 수 없어 배경차이 방식으로 전환합니다: %s", reason)
            holder.segmenter = BackgroundSegmenter()
            monitor.segmenter = holder.segmenter
            monitor._restore_zone()
            holder.status = "fallback"
            repo.add_event(None, "error", f"SAM 3 사용 불가 → 배경차이 방식으로 전환 ({reason})")
        else:
            holder.status = "error"

    if holder.requested == "sam3":
        holder.status = "loading"

        def load_model() -> None:
            try:
                holder.segmenter.load()
                holder.status = "ready"
            except Exception as exc:  # pragma: no cover - 학교 PC 전용
                use_fallback(f"{type(exc).__name__}: {exc}")

        threading.Thread(target=load_model, daemon=True).start()

    # ------------------------------------------------------------ worker
    if start_worker:
        stop = threading.Event()

        def worker() -> None:
            while not stop.is_set():
                try:
                    if not monitor.step():
                        time.sleep(0.03)
                except Exception:  # 측정 실패는 이벤트로 남기고 계속 감시
                    log.exception("프레임 처리 오류")
                    time.sleep(0.2)

        threading.Thread(target=worker, daemon=True).start()

        def on_exit() -> None:
            stop.set()
            try:
                monitor.save_shutdown_snapshot()
            except Exception:
                log.exception("종료 스냅샷 저장 실패")

        atexit.register(on_exit)

    def decode_image(data: bytes) -> np.ndarray:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            abort(400, "이미지를 읽을 수 없습니다.")
        return frame

    def error(message: str, code: int = 400):
        return jsonify({"ok": False, "error": message}), code

    # ------------------------------------------------------------ routes
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/frame")
    def frame():
        monitor.push_frame(decode_image(request.get_data()))
        return ("", 204)

    @app.post("/api/upload")
    def upload():
        """웹캠 없이 사진 파일로 실사할 때 쓴다."""
        file = request.files.get("image")
        if not file:
            return error("image 파일이 필요합니다.")
        monitor.push_frame(decode_image(file.read()))
        monitor.step()  # 움직임 기준 프레임 갱신
        if monitor.zone is None:
            return jsonify({"ok": True, "measured": False})
        try:
            result = monitor.measure(source="upload")
        except RuntimeError as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, "measured": True, **result})

    @app.post("/api/zone")
    def create_zone():
        if holder.status == "loading":
            return error("SAM 3 모델을 불러오는 중입니다. 잠시 후 다시 시도하세요.", 409)
        body = request.get_json(force=True, silent=True) or {}
        try:
            zone = monitor.set_zone(
                name=(body.get("name") or "A4 용지").strip(),
                prompt=(body.get("prompt") or "book").strip(),
                x=int(body["x"]),
                y=int(body["y"]),
                w=int(body["w"]),
                h=int(body["h"]),
                alert_threshold=float(body.get("alert_threshold", 35)),
            )
        except KeyError as exc:
            return error(f"{exc.args[0]} 값이 필요합니다.")
        except (ValueError, RuntimeError) as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, "zone": zone, "status": monitor.status()})

    @app.post("/api/zone/threshold")
    def set_threshold():
        body = request.get_json(force=True, silent=True) or {}
        try:
            value = float(body["alert_threshold"])
            if not 0 < value < 100:
                raise ValueError("알림 기준은 0과 100 사이여야 합니다.")
            monitor.update_threshold(value)
        except (KeyError, ValueError, RuntimeError) as exc:
            return error(str(exc))
        return jsonify({"ok": True, "status": monitor.status()})

    @app.post("/api/measure")
    def measure():
        if holder.status == "loading":
            return error("SAM 3 모델을 불러오는 중입니다.", 409)
        try:
            result = monitor.measure(source="manual")
        except RuntimeError as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, **result})

    @app.post("/api/restart-compare/dismiss")
    def dismiss_compare():
        monitor.dismiss_restart_compare()
        return jsonify({"ok": True})

    @app.get("/api/status")
    def status():
        data = monitor.status()
        data["segmenter"] = {
            "requested": holder.requested,
            "active": holder.segmenter.name,
            "status": holder.status,
            "error": holder.error,
        }
        zone_id = data["zone"]["id"] if data["zone"] else None
        data["events"] = repo.events(zone_id, limit=20)
        data["history"] = [] if zone_id is None else [
            {"level": m["level"], "at": m["created_at"], "source": m["source"]}
            for m in reversed(repo.measurements(zone_id, limit=30))
        ]
        return jsonify(data)

    @app.get("/snapshots/<path:name>")
    def snapshot(name: str):
        return send_from_directory(snapshot_dir, name)

    return app
