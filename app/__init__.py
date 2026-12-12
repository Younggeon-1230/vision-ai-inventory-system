"""Flask 앱 생성."""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from database.repository import Repository
from vision.segmenters import BackgroundSegmenter, create_segmenter

from .catalog import CATALOG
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
            monitor.restore_zones()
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
        if not monitor.zones:
            return jsonify({"ok": True, "measured": False})
        try:
            results = monitor.measure(source="upload")
        except RuntimeError as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, "measured": True, "results": results})

    def model_busy():
        if holder.status == "loading":
            return error("SAM 3 모델을 불러오는 중입니다. 잠시 후 다시 시도하세요.", 409)
        return None

    @app.get("/api/catalog")
    def catalog():
        return jsonify({"items": CATALOG})

    @app.post("/api/auto-detect")
    def auto_detect():
        if (busy := model_busy()) is not None:
            return busy
        body = request.get_json(force=True, silent=True) or {}
        fills = body.get("fills") or {}
        if not isinstance(fills, dict):
            return error("fills는 {품목 이름: 비율(%)} 형태여야 합니다.")
        for name, value in fills.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 30 <= value <= 100:
                return error(f"'{name}'의 현재 재고 가정은 30~100% 사이의 숫자여야 합니다.")
        try:
            result = monitor.auto_detect(fills)
        except RuntimeError as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, **result})

    @app.post("/api/zones")
    def create_zone():
        if (busy := model_busy()) is not None:
            return busy
        body = request.get_json(force=True, silent=True) or {}
        try:
            zone = monitor.add_zone(
                name=(body.get("name") or "A4 용지").strip(),
                prompt=(body.get("prompt") or "book").strip(),
                x=int(body["x"]),
                y=int(body["y"]),
                w=int(body["w"]),
                h=int(body["h"]),
                alert_threshold=parse_threshold(body.get("alert_threshold", 35)),
                direction=(body.get("direction") or "up").strip(),
                capacity=body.get("capacity"),
                tolerance=body.get("tolerance", 1),
            )
        except KeyError as exc:
            return error(f"{exc.args[0]} 값이 필요합니다.")
        except (ValueError, RuntimeError) as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, "zone": zone})

    def parse_threshold(value) -> float:
        value = float(value)
        if not 0 < value < 100:
            raise ValueError("알림 기준은 0과 100 사이여야 합니다.")
        return value

    @app.patch("/api/zones/<int:zone_id>")
    def update_zone(zone_id: int):
        body = request.get_json(force=True, silent=True) or {}
        if zone_id not in monitor.zones:
            return error("구역을 찾을 수 없습니다.", 404)
        if not any(k in body for k in ("alert_threshold", "capacity", "tolerance")):
            return error("alert_threshold, capacity, tolerance 중 하나가 필요합니다.")
        try:
            if "alert_threshold" in body:
                monitor.update_threshold(zone_id, parse_threshold(body.get("alert_threshold")))
            if "capacity" in body or "tolerance" in body:
                rt = monitor.get_zone(zone_id)
                monitor.update_ledger_settings(
                    zone_id, body.get("capacity", rt.capacity), body.get("tolerance", rt.tolerance)
                )
        except (TypeError, ValueError) as exc:
            return error(str(exc) if isinstance(exc, ValueError) else "값의 형식이 올바르지 않습니다.")
        return jsonify({"ok": True, "zone": monitor.get_zone(zone_id).to_status()})

    @app.put("/api/zones/<int:zone_id>/rect")
    def relocate_zone(zone_id: int):
        """카메라가 움직였을 때 기존 구역의 위치만 다시 지정한다."""
        if (busy := model_busy()) is not None:
            return busy
        if zone_id not in monitor.zones:
            return error("구역을 찾을 수 없습니다.", 404)
        body = request.get_json(force=True, silent=True) or {}
        try:
            zone = monitor.relocate_zone(zone_id, int(body["x"]), int(body["y"]), int(body["w"]), int(body["h"]))
        except KeyError as exc:
            return error(f"{exc.args[0]} 값이 필요합니다.")
        except (ValueError, RuntimeError) as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, "zone": zone})

    @app.post("/api/zones/<int:zone_id>/ledger")
    def post_ledger(zone_id: int):
        """장부 전표 등록: kind = in(입고) / out(출고) / set(장부 수량 입력) / adjust(재고 조정)."""
        if zone_id not in monitor.zones:
            return error("구역을 찾을 수 없습니다.", 404)
        body = request.get_json(force=True, silent=True) or {}
        try:
            zone = monitor.ledger(zone_id, (body.get("kind") or "").strip(), body.get("qty"), (body.get("memo") or "").strip())
        except (TypeError, ValueError) as exc:
            return error(str(exc) if isinstance(exc, ValueError) else "수량 형식이 올바르지 않습니다.")
        except RuntimeError as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, "zone": zone})

    @app.post("/api/zones/<int:zone_id>/ledger/start")
    def post_ledger_start(zone_id: int):
        """장부 시작: 최대 수량·초기 장부 수량·허용 오차를 한 번에 저장한다."""
        if zone_id not in monitor.zones:
            return error("구역을 찾을 수 없습니다.", 404)
        body = request.get_json(force=True, silent=True) or {}
        try:
            zone = monitor.start_ledger(zone_id, body.get("capacity"), body.get("book_qty"), body.get("tolerance", 1))
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "zone": zone})

    @app.get("/api/zones/<int:zone_id>/transactions")
    def get_transactions(zone_id: int):
        return jsonify({"ok": True, "transactions": repo.transactions(zone_id, limit=50)})

    @app.delete("/api/zones")
    def delete_all_zones():
        return jsonify({"ok": True, "removed": monitor.remove_all_zones()})

    @app.delete("/api/zones/<int:zone_id>")
    def delete_zone(zone_id: int):
        try:
            monitor.remove_zone(zone_id)
        except KeyError as exc:
            return error(str(exc.args[0]), 404)
        return jsonify({"ok": True})

    @app.post("/api/measure")
    def measure():
        if (busy := model_busy()) is not None:
            return busy
        body = request.get_json(force=True, silent=True) or {}
        try:
            results = monitor.measure(body.get("zone_id"), source="manual")
        except KeyError as exc:
            return error(str(exc.args[0]), 404)
        except RuntimeError as exc:
            return error(str(exc), 409)
        return jsonify({"ok": True, "results": results})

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
        data["events"] = repo.events(limit=40)
        # 움직임 기록에 묻히지 않도록, 입출고·장부·알림 탭은 motion을 뺀 최근 100건에서 거른다
        data["events_important"] = repo.events(limit=100, exclude_kinds=["motion"])
        for zone in data["zones"]:
            zone["history"] = [
                {"level": m["level"], "at": m["created_at"], "source": m["source"]}
                for m in reversed(repo.measurements(zone["id"], limit=30))
            ]
        today = datetime.now().strftime("%Y-%m-%dT00:00:00")
        counts = repo.event_counts(today)
        data["today"] = {"increase": counts.get("increase", 0), "decrease": counts.get("decrease", 0),
                         "alert": counts.get("alert", 0)}
        measured = [z["last_measured_at"] for z in data["zones"] if z["last_measured_at"]]
        data["last_measured_at"] = max(measured) if measured else None
        return jsonify(data)

    @app.get("/snapshots/<path:name>")
    def snapshot(name: str):
        return send_from_directory(snapshot_dir, name)

    return app
