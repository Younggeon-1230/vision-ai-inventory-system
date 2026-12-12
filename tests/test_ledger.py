"""장부-실사 불일치 시나리오.

구역 높이 300px, 최대 10개 → 30px = 1개.
- 카메라가 본 입고·반출은 장부를 바꾸지 않는다.
- 장부는 전표(입고·출고·설정·조정)로만 바뀐다.
"""

import time

import pytest

from app.monitor import MonitorSettings, ZoneMonitor
from database.repository import Repository
from vision.segmenters import BackgroundSegmenter

from .synthetic import ROI, scene


def make_monitor(tmp_path, grace):
    repo = Repository(tmp_path / "t.db")
    m = ZoneMonitor(repo, BackgroundSegmenter(), tmp_path / "snap", MonitorSettings(mismatch_grace_sec=grace))
    return m, repo


def feed(m, frame, times=1):
    for _ in range(times):
        m.push_frame(frame)
        m.step()


def move_then_settle(m, final_frame):
    for x in range(40, 600, 60):
        feed(m, scene(150, hand_x=x))
    feed(m, final_frame, 6)


def kinds(m, zid):
    return [e["kind"] for e in m.repo.events(zid, limit=200)]


def test_ledger_scenario(tmp_path):
    m, repo = make_monitor(tmp_path, grace=0)
    feed(m, scene(180))
    zid = m.add_zone("A4 용지", "book", **ROI, alert_threshold=15, capacity=10)["id"]
    z = m.get_zone(zid)
    assert z.observed_qty == 6 and z.ledger_state() == "unset"

    # 실사값으로 장부 시작 → 일치
    m.ledger(zid, "adjust")
    assert z.book_qty == 6 and z.ledger_state() == "match"

    # 출고 전표 2개 등록 → 아직 실물이 그대로 → 전표 처리 후 실물 변화 미확인
    m.ledger(zid, "out", 2, memo="회의실 요청")
    assert z.book_qty == 4 and z.ledger_state() == "mismatch" and z.mismatch_cause == "txn"
    assert "전표 처리 후 실물 재고 변화 미확인" in m.status()["mismatches"][0]["message"]

    # 실제로 2개를 빼면 → 카메라 반출 감지 + 장부와 일치
    move_then_settle(m, scene(120))
    assert z.observed_qty == 4 and z.ledger_state() == "match"
    assert "decrease" in kinds(m, zid) and "mismatch_cleared" in kinds(m, zid)
    assert z.book_qty == 4  # 카메라가 반출을 봤다고 장부가 바뀌지는 않는다

    # 전표 없이 2개를 더 빼면 → 미등록 반출
    move_then_settle(m, scene(60))
    assert z.observed_qty == 2 and z.ledger_state() == "mismatch" and z.mismatch_cause == "loss"
    assert "미등록 반출" in z.mismatch_message()

    # 재고 조정 → 장부 = 실사
    m.ledger(zid, "adjust")
    assert z.book_qty == 2 and z.ledger_state() == "match"

    # 허용 오차(±1) 안의 차이는 일치로 본다
    move_then_settle(m, scene(90))
    assert z.observed_qty == 3 and z.ledger_state() == "match"

    txns = repo.transactions(zid)
    assert [t["kind"] for t in reversed(txns)] == ["adjust", "out", "adjust"]
    assert txns[1]["book_before"] == 6 and txns[1]["book_after"] == 4 and txns[1]["memo"] == "회의실 요청"
    repo.close()


def test_grace_period_absorbs_paperwork_delay(tmp_path):
    m, repo = make_monitor(tmp_path, grace=0.3)
    feed(m, scene(180))
    zid = m.add_zone("A4 용지", "book", **ROI, alert_threshold=15, capacity=10)["id"]
    m.ledger(zid, "set", 6)
    z = m.get_zone(zid)

    # 먼저 물건을 빼고, 유예 시간 안에 출고 전표를 등록하면 경고 없이 일치
    move_then_settle(m, scene(120))
    assert z.ledger_state() == "pending" and z.mismatch_cause == "loss"
    m.ledger(zid, "out", 2)
    assert z.ledger_state() == "match"
    assert "mismatch" not in kinds(m, zid)

    # 전표 없이 빼고 유예 시간이 지나면 불일치 경고
    move_then_settle(m, scene(60))
    assert z.ledger_state() == "pending"
    time.sleep(0.35)
    m.tick()
    assert z.ledger_state() == "mismatch" and "mismatch" in kinds(m, zid)
    repo.close()


def test_ledger_validation(tmp_path):
    m, repo = make_monitor(tmp_path, grace=0)
    feed(m, scene(180))
    plain = m.add_zone("노트", "notebook", **ROI, alert_threshold=15)["id"]
    with pytest.raises(ValueError):
        m.ledger(plain, "in", 1)  # 최대 수량이 없는 구역
    assert m.get_zone(plain).ledger_state() == "off"

    m.update_ledger_settings(plain, 10, 1)
    with pytest.raises(ValueError):
        m.ledger(plain, "in", 1)  # 장부를 시작하기 전
    m.ledger(plain, "set", 3)
    with pytest.raises(ValueError):
        m.ledger(plain, "out", 5)  # 장부보다 많이 출고
    with pytest.raises(ValueError):
        m.ledger(plain, "out", "abc")
    with pytest.raises(ValueError):
        m.ledger(plain, "move", 1)
    with pytest.raises(ValueError):
        m.add_zone("이상한 수량", "box", **dict(ROI, x=10), alert_threshold=15, capacity=5000)
    repo.close()


def test_empty_zone_then_start_ledger(tmp_path):
    """빈 구역은 오류 없이 감시를 시작하고, 필요할 때 [장부 시작]으로 장부를 켠다."""
    m, repo = make_monitor(tmp_path, grace=0)
    feed(m, scene(0))
    zid = m.add_zone("A4 용지", "book", **ROI, alert_threshold=15)["id"]
    z = m.get_zone(zid)
    assert "error" not in kinds(m, zid)
    assert z.level == 0 and z.ledger_state() == "off"
    assert any("초기 실사: 재고 없음" in e["message"] for e in repo.events(zid, limit=50))
    assert not list((tmp_path / "snap").glob("raw_*"))

    m.start_ledger(zid, capacity=10, book_qty=0)
    assert z.ledger_state() == "match"
    txn = repo.transactions(zid)[0]
    assert txn["kind"] == "open" and txn["book_before"] is None and txn["book_after"] == 0
    assert any("장부 시작 · 최대 10개 · 기초 재고 0개" in e["message"] for e in repo.events(zid, limit=50))

    m.ledger(zid, "in", 5)  # 입고 전표 → 아직 물건이 없다
    assert z.ledger_state() == "mismatch" and z.mismatch_cause == "txn"

    move_then_settle(m, scene(150))  # 실제로 물건을 채우면 일치
    assert z.observed_qty == 5 and z.ledger_state() == "match"
    repo.close()


def test_zero_after_stock_is_a_diagnostic(tmp_path):
    """있던 재고가 갑자기 0이 되면 인식 실패일 수 있으므로 진단 기록과 원본 사진을 남긴다 (오류는 아니다)."""
    m, repo = make_monitor(tmp_path, grace=0)
    feed(m, scene(150))
    zid = m.add_zone("A4 용지", "book", **ROI, alert_threshold=15)["id"]
    assert m.get_zone(zid).level > 0 and "error" not in kinds(m, zid)
    move_then_settle(m, scene(0))
    assert m.get_zone(zid).level == 0
    assert "diagnostic" in kinds(m, zid) and "error" not in kinds(m, zid)
    assert list((tmp_path / "snap").glob("raw_*"))
    repo.close()


def test_start_ledger_validation(tmp_path):
    m, repo = make_monitor(tmp_path, grace=0)
    feed(m, scene(150))
    zid = m.add_zone("노트", "notebook", **ROI, alert_threshold=15)["id"]
    for cap, book, tol in [(0, 1, 1), (1000, 1, 1), (None, 1, 1), (10, -1, 1), (10, None, 1), (10, "abc", 1), (10, 1, 100)]:
        with pytest.raises(ValueError):
            m.start_ledger(zid, cap, book, tol)
    assert m.get_zone(zid).ledger_state() == "off" and repo.transactions(zid) == []
    with pytest.raises(ValueError):
        m.ledger(zid, "open", 3)  # "open"은 start_ledger 전용
    repo.close()
