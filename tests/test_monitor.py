"""시연 시나리오를 그대로 따라가는 테스트.

책 200px(약 67%) → 책 추가(약 97%) → 책 여러 권 반출(30%) → 35% 미만 알림
여러 구역: 한쪽 구역만 바뀌면 그 구역만 기록되고 알림도 그 구역만 뜬다.
"""

import pytest

from app.monitor import MonitorSettings, ZoneMonitor, alert_message
from database.repository import Repository
from vision.segmenters import BackgroundSegmenter

from .synthetic import ROI, ROI_LEFT, ROI_RIGHT, scene, two_stacks


@pytest.fixture
def monitor(tmp_path):
    repo = Repository(tmp_path / "t.db")
    m = ZoneMonitor(repo, BackgroundSegmenter(), tmp_path / "snap", MonitorSettings(still_frames=4))
    yield m
    repo.close()


def feed(m, frame, times=1):
    for _ in range(times):
        m.push_frame(frame)
        m.step()


def move_hand_then_settle(m, final_frame, settle_frames=6):
    for x in range(40, 600, 60):  # 손이 구역을 가로지르며 움직임
        feed(m, scene(150, hand_x=x))
    feed(m, final_frame, settle_frames)


def kinds(m, zone_id):
    return [e["kind"] for e in m.repo.events(zone_id, limit=100)]


def test_demo_scenario(monitor):
    m = monitor
    feed(m, scene(200))
    zid = m.add_zone("A4 용지", "book", **ROI, alert_threshold=35)["id"]
    z = m.get_zone(zid)
    assert z.level == pytest.approx(66.7, abs=2)
    assert not z.alert_active

    # 책 추가 → 움직임 감지 → 안정 후 자동 실사 → 증가
    move_hand_then_settle(m, scene(290))
    assert z.level == pytest.approx(96.7, abs=2)
    assert "motion" in kinds(m, zid) and "increase" in kinds(m, zid)

    # 책 여러 권 반출 → 감소 + 35% 미만 알림
    move_hand_then_settle(m, scene(90))
    assert z.level == pytest.approx(30.0, abs=2)
    assert z.alert_active
    alerts = [e for e in m.repo.events(zid, limit=100) if e["kind"] == "alert"]
    assert alerts[0]["message"] == "A4 용지의 재고가 35% 미만입니다. 추가 보충이 필요합니다."
    assert m.status()["alerts"][0]["message"] == alert_message("A4 용지", 35)

    # 다시 보충 → 알림 해제
    move_hand_then_settle(m, scene(200))
    assert not z.alert_active
    assert "alert_cleared" in kinds(m, zid)


def test_no_measure_while_still_moving(monitor):
    m = monitor
    feed(m, scene(200))
    zid = m.add_zone("A4 용지", "book", **ROI, alert_threshold=35)["id"]
    count_before = len(m.repo.measurements(zid))
    for x in range(200, 400, 25):  # 손이 구역 안에서 계속 움직이는 중
        feed(m, scene(150, hand_x=x))
    assert m.get_zone(zid).state == "moving" and m.overall_state() == "moving"
    assert len(m.repo.measurements(zid)) == count_before


def test_threshold_change_triggers_alert(monitor):
    m = monitor
    feed(m, scene(200))
    zid = m.add_zone("A4 용지", "book", **ROI, alert_threshold=35)["id"]
    m.update_threshold(zid, 70)
    assert m.get_zone(zid).alert_active


def test_two_zones_are_independent(monitor):
    m = monitor
    feed(m, two_stacks(200, 200))
    a4 = m.add_zone("A4 용지", "book", **ROI_LEFT, alert_threshold=35)["id"]
    cup = m.add_zone("종이컵", "box", **ROI_RIGHT, alert_threshold=35)["id"]
    assert len(m.status()["zones"]) == 2

    # 손이 오른쪽 구역에서만 움직이고, 오른쪽 재고만 줄어든다
    for x in range(420, 560, 30):
        feed(m, two_stacks(200, 150, hand_x=x))
    feed(m, two_stacks(200, 60), 6)

    assert m.get_zone(a4).level == pytest.approx(66.7, abs=2)
    assert m.get_zone(cup).level == pytest.approx(20.0, abs=2)
    assert "decrease" in kinds(m, cup) and "decrease" not in kinds(m, a4)
    st = m.status()
    assert [a["zone_id"] for a in st["alerts"]] == [cup]
    assert st["alerts"][0]["message"] == alert_message("종이컵", 35)

    # 구역 삭제 → 목록과 알림에서 빠진다. 같은 이름 중복은 막는다.
    m.remove_zone(cup)
    assert [z["id"] for z in m.status()["zones"]] == [a4] and not m.status()["alerts"]
    with pytest.raises(ValueError):
        m.add_zone("A4 용지", "book", **ROI_RIGHT, alert_threshold=35)


def test_zone_limit(monitor):
    m = monitor
    m.settings.max_zones = 1
    feed(m, two_stacks(200, 200))
    m.add_zone("A4 용지", "book", **ROI_LEFT, alert_threshold=35)
    with pytest.raises(ValueError):
        m.add_zone("종이컵", "box", **ROI_RIGHT, alert_threshold=35)


def test_restart_compare(tmp_path):
    repo = Repository(tmp_path / "t.db")
    m1 = ZoneMonitor(repo, BackgroundSegmenter(), tmp_path / "snap")
    feed(m1, scene(200))
    m1.add_zone("A4 용지", "book", **ROI, alert_threshold=35)
    m1.save_shutdown_snapshot()

    # 서버 재시작: 같은 DB, 새 모니터. 꺼져 있던 동안 책이 줄어든 상황.
    import time
    time.sleep(1.1)  # created_at이 초 단위라 세션 시작 시각을 구분
    m2 = ZoneMonitor(repo, BackgroundSegmenter(), tmp_path / "snap")
    zone = m2.status()["zones"][0]
    assert zone["pending_restart_check"]
    feed(m2, scene(90), times=12)  # 카메라가 켜지면 몇 프레임 뒤 자동으로 비교 실사
    cmp = m2.status()["restart_compare"][0]
    assert cmp["changed"] and cmp["diff"] < -30 and cmp["name"] == "A4 용지"
    assert cmp["before"]["image"] and cmp["after"]["image"]
    assert "restart_diff" in [e["kind"] for e in repo.events(zone["id"], limit=50)]
    repo.close()


def test_relocate_zone_after_camera_moved(monitor):
    import numpy as np

    m = monitor
    feed(m, two_stacks(200, 200))
    zid = m.add_zone("A4 용지", "book", **ROI_LEFT, alert_threshold=35)["id"]

    # 누가 카메라를 건드려 화면이 오른쪽으로 40px 밀렸다 → 구역을 다시 그린다
    shifted = np.roll(two_stacks(200, 200), 40, axis=1)
    feed(m, shifted, 3)
    moved = dict(ROI_LEFT, x=ROI_LEFT["x"] + 40)
    zone = m.relocate_zone(zid, **moved)

    assert zone["x"] == moved["x"] and zone["name"] == "A4 용지" and zone["alert_threshold"] == 35
    assert zone["level"] == pytest.approx(66.7, abs=2)
    ks = kinds(m, zid)
    assert "increase" not in ks and "decrease" not in ks  # 위치 변경은 입출고가 아니다
    assert len(m.repo.measurements(zid)) == 2  # 초기 실사 + 재설정 후 실사

    assert m.remove_all_zones() == 1 and m.status()["zones"] == []


def test_standing_binders_zone(monitor):
    from .synthetic import SHELF_ROI, binders

    m = monitor
    feed(m, binders(7))
    zone = m.add_zone("파일철", "binder", **SHELF_ROI, alert_threshold=35, direction="right")
    zid = zone["id"]
    assert zone["direction"] == "right" and zone["level"] == pytest.approx(70.0, abs=2)
    assert zone["edge_x"] == pytest.approx(SHELF_ROI["x"] + 280, abs=8)

    # 파일철 5개를 빼 간다 → 반출 + 부족 알림
    for x in range(120, 420, 60):
        feed(m, binders(5, hand_x=x))
    feed(m, binders(2), 6)
    z = m.get_zone(zid)
    assert z.level == pytest.approx(20.0, abs=2)
    assert "decrease" in kinds(m, zid) and z.alert_active

    with pytest.raises(ValueError):
        m.add_zone("이상한 방향", "box", **ROI_RIGHT, alert_threshold=35, direction="down")
