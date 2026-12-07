import sqlite3

from database.repository import Repository


def test_old_database_gets_direction_column(tmp_path):
    """오늘 이전에 만든 runtime DB(direction 칼럼 없음)도 그대로 열린다."""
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
    assert repo.active_zones()[0]["direction"] == "up"
    repo.close()
