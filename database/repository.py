"""SQLite 저장소. 표준 라이브러리 sqlite3만 사용한다."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Repository:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """예전 DB 파일에 새 칼럼을 추가한다 (기존 기록은 그대로 둔다)."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(zones)").fetchall()}
        if "direction" not in cols:
            self._conn.execute("ALTER TABLE zones ADD COLUMN direction TEXT NOT NULL DEFAULT 'up'")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # ---- zones ---------------------------------------------------------
    def create_zone(
        self, name: str, prompt: str, x: int, y: int, w: int, h: int, alert_threshold: float, direction: str = "up"
    ) -> int:
        cur = self._execute(
            "INSERT INTO zones (name, prompt, x, y, w, h, alert_threshold, direction, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (name, prompt, x, y, w, h, alert_threshold, direction, now_iso()),
        )
        return int(cur.lastrowid)

    def active_zones(self) -> list[dict]:
        return self._query("SELECT * FROM zones WHERE active = 1 ORDER BY id")

    def zone(self, zone_id: int) -> dict | None:
        rows = self._query("SELECT * FROM zones WHERE id = ?", (zone_id,))
        return rows[0] if rows else None

    def deactivate_zone(self, zone_id: int) -> None:
        self._execute("UPDATE zones SET active = 0 WHERE id = ?", (zone_id,))

    def update_zone_rect(self, zone_id: int, x: int, y: int, w: int, h: int) -> None:
        self._execute("UPDATE zones SET x = ?, y = ?, w = ?, h = ? WHERE id = ?", (x, y, w, h, zone_id))

    def update_threshold(self, zone_id: int, threshold: float) -> None:
        self._execute("UPDATE zones SET alert_threshold = ? WHERE id = ?", (threshold, zone_id))

    def save_bg_lab(self, zone_id: int, lab: list[float] | None) -> None:
        self._execute("UPDATE zones SET bg_lab = ? WHERE id = ?", (json.dumps(lab) if lab else None, zone_id))

    # ---- measurements --------------------------------------------------
    def add_measurement(
        self, zone_id: int, level: float, instances: int, source: str, segmenter: str, image_path: str | None
    ) -> int:
        cur = self._execute(
            "INSERT INTO measurements (zone_id, level, instances, source, segmenter, image_path, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (zone_id, level, instances, source, segmenter, image_path, now_iso()),
        )
        return int(cur.lastrowid)

    def last_measurement(self, zone_id: int, before: str | None = None) -> dict | None:
        if before:
            rows = self._query(
                "SELECT * FROM measurements WHERE zone_id = ? AND created_at < ? ORDER BY id DESC LIMIT 1",
                (zone_id, before),
            )
        else:
            rows = self._query("SELECT * FROM measurements WHERE zone_id = ? ORDER BY id DESC LIMIT 1", (zone_id,))
        return rows[0] if rows else None

    def measurements(self, zone_id: int, limit: int = 50) -> list[dict]:
        return self._query(
            "SELECT * FROM measurements WHERE zone_id = ? ORDER BY id DESC LIMIT ?", (zone_id, limit)
        )

    # ---- events --------------------------------------------------------
    def add_event(
        self,
        zone_id: int | None,
        kind: str,
        message: str,
        level_before: float | None = None,
        level_after: float | None = None,
    ) -> int:
        cur = self._execute(
            "INSERT INTO events (zone_id, kind, message, level_before, level_after, created_at) VALUES (?,?,?,?,?,?)",
            (zone_id, kind, message, level_before, level_after, now_iso()),
        )
        return int(cur.lastrowid)

    def events(self, zone_id: int | None = None, limit: int = 30) -> list[dict]:
        base = "SELECT e.*, z.name AS zone_name FROM events e LEFT JOIN zones z ON z.id = e.zone_id"
        if zone_id is None:
            return self._query(f"{base} ORDER BY e.id DESC LIMIT ?", (limit,))
        return self._query(f"{base} WHERE e.zone_id = ? ORDER BY e.id DESC LIMIT ?", (zone_id, limit))

    def event_counts(self, since: str) -> dict[str, int]:
        rows = self._query("SELECT kind, COUNT(*) AS n FROM events WHERE created_at >= ? GROUP BY kind", (since,))
        return {r["kind"]: int(r["n"]) for r in rows}
