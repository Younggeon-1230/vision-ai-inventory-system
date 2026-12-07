import sqlite3

from database.repository import Repository


def test_old_database_gets_direction_column(tmp_path):
    """예전 runtime DB(direction·장부 칼럼, transactions 테이블 없음)도 그대로 열린다."""
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE zones (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, prompt TEXT NOT NULL,"
        " x INTEGER NOT NULL, y INTEGER NOT NULL, w INTEGER NOT NULL, h INTEGER NOT NULL,"
        " alert_threshold REAL NOT NULL DEFAULT 35, bg_lab TEXT, active INTEGER NOT NULL DEFAULT 1,"
        " created_at TEXT NOT NULL)"
    )
    con.execute("INSERT INTO zones (name, prompt, x, y, w, h, created_at) VALUES ('A4 용지','book',1,2,3,4,'t')")
    con.commit()
    con.close()

    repo = Repository(db)
    zone = repo.active_zones()[0]
    assert zone["direction"] == "up" and zone["capacity"] is None and zone["book_qty"] is None
    assert zone["tolerance"] == 1
    assert repo.transactions(zone["id"]) == []
    repo.close()
