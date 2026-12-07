-- 재고 감시 구역 (품목마다 하나. 예: A4 용지, 복사용지 박스, 종이컵)
CREATE TABLE IF NOT EXISTS zones (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL,          -- 표시 이름 (예: A4 용지)
    prompt          TEXT    NOT NULL,          -- 비전 모델 프롬프트 (예: book)
    x               INTEGER NOT NULL,
    y               INTEGER NOT NULL,
    w               INTEGER NOT NULL,
    h               INTEGER NOT NULL,
    alert_threshold REAL    NOT NULL DEFAULT 35,  -- 이 값(%) 미만이면 알림
    direction       TEXT    NOT NULL DEFAULT 'up', -- 측정 방향: up(쌓기) / right·left(꽂기)
    capacity        INTEGER,                    -- 가득 찼을 때 수량. 있으면 실사 수량(약 n개)과 장부를 비교한다
    book_qty        INTEGER,                    -- 장부 수량 (사용자가 설정하기 전에는 NULL)
    tolerance       INTEGER NOT NULL DEFAULT 1, -- 장부-실사 허용 오차 (±개)
    bg_lab          TEXT,                       -- 배경 기준색 (background 세그멘터용, JSON)
    active          INTEGER NOT NULL DEFAULT 1,
    created_at      TEXT    NOT NULL
);

-- 실사(측정) 기록: 재고율과 그때의 화면
CREATE TABLE IF NOT EXISTS measurements (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    zone_id     INTEGER NOT NULL REFERENCES zones(id),
    level       REAL    NOT NULL,              -- 재고율 (%)
    instances   INTEGER NOT NULL DEFAULT 0,    -- 인식된 물품 수
    source      TEXT    NOT NULL,              -- init / auto / manual / upload / restart / shutdown
    segmenter   TEXT    NOT NULL,
    image_path  TEXT,                          -- 저장된 화면 파일명
    created_at  TEXT    NOT NULL
);

-- 이벤트 로그: 움직임, 입고(증가), 반출(감소), 알림 등
CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    zone_id      INTEGER REFERENCES zones(id),
    kind         TEXT    NOT NULL,
    message      TEXT    NOT NULL,
    level_before REAL,
    level_after  REAL,
    created_at   TEXT    NOT NULL
);

-- 장부 전표: 입고 / 출고 / 장부 설정 / 재고 조정 (장부 수량이 왜 바뀌었는지 남긴다)
CREATE TABLE IF NOT EXISTS transactions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    zone_id     INTEGER NOT NULL REFERENCES zones(id),
    kind        TEXT    NOT NULL,              -- in / out / set / adjust / open(장부 시작)
    qty         INTEGER NOT NULL,              -- 전표 수량 (set·adjust는 설정한 장부 수량)
    book_before INTEGER,
    book_after  INTEGER NOT NULL,
    memo        TEXT,
    created_at  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transactions_zone ON transactions(zone_id, id);
CREATE INDEX IF NOT EXISTS idx_measurements_zone ON measurements(zone_id, id);
CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone_id, id);
