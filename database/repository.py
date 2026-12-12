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
        added = {
            "direction": "TEXT NOT NULL DEFAULT 'up'",
            "capacity": "INTEGER",
            "book_qty": "INTEGER",
            "tolerance": "INTEGER NOT NULL DEFAULT 1",
        }
        for name, ddl in added.items():
            if name not in cols:
                self._conn.execute(f"ALTER TABLE zones ADD COLUMN {name} {ddl}")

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
    ) -> int:
        cur = self._execute(
            "INSERT INTO zones (name, prompt, x, y, w, h, alert_threshold, direction, capacity, tolerance, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (name, prompt, x, y, w, h, alert_threshold, direction, capacity, tolerance, now_iso()),
        )
        return int(cur.lastrowid)

    def active_zones(self) -> list[dict]:
        return self._query("SELECT * FROM zones WHERE active = 1 ORDER BY id")

    def zone(self, zone_id: int) -> dict | None:
        rows = self._query("SELECT * FROM zones WHERE id = ?", (zone_id,))
        return rows[0] if rows else None

    def deactivate_zone(self, zone_id: int) -> None:
        self._execute("UPDATE zones SET active = 0 WHERE id = ?", (zone_id,))

    def update_ledger_settings(self, zone_id: int, capacity: int | None, tolerance: int) -> None:
        self._execute("UPDATE zones SET capacity = ?, tolerance = ? WHERE id = ?", (capacity, tolerance, zone_id))

    def update_book_qty(self, zone_id: int, qty: int | None) -> None:
        self._execute("UPDATE zones SET book_qty = ? WHERE id = ?", (qty, zone_id))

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

    # ---- ledger transactions -------------------------------------------
    def add_transaction(
        self, zone_id: int, kind: str, qty: int, book_before: int | None, book_after: int, memo: str = ""
    ) -> int:
        cur = self._execute(
            "INSERT INTO transactions (zone_id, kind, qty, book_before, book_after, memo, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (zone_id, kind, qty, book_before, book_after, memo or None, now_iso()),
        )
        return int(cur.lastrowid)

    def transactions(self, zone_id: int, limit: int = 50) -> list[dict]:
        return self._query("SELECT * FROM transactions WHERE zone_id = ? ORDER BY id DESC LIMIT ?", (zone_id, limit))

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

    def events(
        self,
        zone_id: int | None = None,
        limit: int = 30,
        kinds: list[str] | None = None,
        exclude_kinds: list[str] | None = None,
    ) -> list[dict]:
        """최근 이벤트. kinds = 이 종류만, exclude_kinds = 이 종류는 뺀다 (둘 다 없으면 전부)."""
        base = "SELECT e.*, z.name AS zone_name FROM events e LEFT JOIN zones z ON z.id = e.zone_id"
        where, params = [], []
        if zone_id is not None:
            where.append("e.zone_id = ?")
            params.append(zone_id)
        if kinds:
            where.append(f"e.kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if exclude_kinds:
            where.append(f"e.kind NOT IN ({','.join('?' * len(exclude_kinds))})")
            params.extend(exclude_kinds)
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        return self._query(f"{base}{clause} ORDER BY e.id DESC LIMIT ?", (*params, limit))

    def event_counts(self, since: str) -> dict[str, int]:
        rows = self._query("SELECT kind, COUNT(*) AS n FROM events WHERE created_at >= ? GROUP BY kind", (since,))
        return {r["kind"]: int(r["n"]) for r in rows}
