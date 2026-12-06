"""시연 시나리오를 그대로 따라가는 테스트.

책 200px(약 67%) → 책 추가(약 97%) → 책 여러 권 반출(30%) → 35% 미만 알림
"""

import pytest

from app.monitor import MonitorSettings, ZoneMonitor, alert_message
from database.repository import Repository
from vision.segmenters import BackgroundSegmenter

from .synthetic import ROI, scene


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


def kinds(m):
    return [e["kind"] for e in m.repo.events(m.zone["id"], limit=100)]


def test_demo_scenario(monitor):
    m = monitor
    feed(m, scene(200))
    m.set_zone("A4 용지", "book", **ROI, alert_threshold=35)
    assert m.level == pytest.approx(66.7, abs=2)
    assert not m.alert_active

    # 책 추가 → 움직임 감지 → 안정 후 자동 실사 → 증가
    move_hand_then_settle(m, scene(290))
    assert m.level == pytest.approx(96.7, abs=2)
    assert "motion" in kinds(m) and "increase" in kinds(m)

    # 책 여러 권 반출 → 감소 + 35% 미만 알림
    move_hand_then_settle(m, scene(90))
    assert m.level == pytest.approx(30.0, abs=2)
    assert m.alert_active
    alerts = [e for e in m.repo.events(m.zone["id"], limit=100) if e["kind"] == "alert"]
    assert alerts[0]["message"] == "A4 용지의 재고가 35% 미만입니다. 추가 보충이 필요합니다."
    assert m.status()["alert"]["message"] == alert_message("A4 용지", 35)

    # 다시 보충 → 알림 해제
    move_hand_then_settle(m, scene(200))
    assert not m.alert_active
    assert "alert_cleared" in kinds(m)


def test_no_measure_while_still_moving(monitor):
    m = monitor
    feed(m, scene(200))
    m.set_zone("A4 용지", "book", **ROI, alert_threshold=35)
    count_before = len(m.repo.measurements(m.zone["id"]))
    for x in range(200, 400, 25):  # 손이 구역 안에서 계속 움직이는 중
        feed(m, scene(150, hand_x=x))
    assert m.state == "moving"
    assert len(m.repo.measurements(m.zone["id"])) == count_before


def test_threshold_change_triggers_alert(monitor):
    m = monitor
    feed(m, scene(200))
    m.set_zone("A4 용지", "book", **ROI, alert_threshold=35)
    m.update_threshold(70)
    assert m.alert_active


def test_restart_compare(tmp_path):
    repo = Repository(tmp_path / "t.db")
    m1 = ZoneMonitor(repo, BackgroundSegmenter(), tmp_path / "snap")
    feed(m1, scene(200))
    m1.set_zone("A4 용지", "book", **ROI, alert_threshold=35)
    m1.save_shutdown_snapshot()

    # 서버 재시작: 같은 DB, 새 모니터. 꺼져 있던 동안 책이 줄어든 상황.
    import time
    time.sleep(1.1)  # created_at이 초 단위라 세션 시작 시각을 구분
    m2 = ZoneMonitor(repo, BackgroundSegmenter(), tmp_path / "snap")
    assert m2.zone is not None and m2.status()["pending_restart_check"]
    feed(m2, scene(90), times=12)  # 카메라가 켜지면 몇 프레임 뒤 자동으로 비교 실사
    cmp = m2.status()["restart_compare"]
    assert cmp["changed"] and cmp["diff"] < -30
    assert cmp["before"]["image"] and cmp["after"]["image"]
    assert "restart_diff" in [e["kind"] for e in repo.events(m2.zone["id"], limit=50)]
    repo.close()
