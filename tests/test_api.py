import cv2
import pytest

from app import create_app

from .synthetic import ROI, scene


def jpeg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


@pytest.fixture
def client(tmp_path):
    app = create_app({"DATA_DIR": tmp_path, "SEGMENTER": "background", "START_WORKER": False})
    yield app.test_client()
    app.extensions["repo"].close()


def test_index_page(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "창고 재고 실사 시스템" in res.get_data(as_text=True)


def test_zone_requires_frame(client):
    res = client.post("/api/zone", json={**ROI, "alert_threshold": 35})
    assert res.status_code == 409


def test_frame_zone_measure_status(client):
    assert client.post("/frame", data=jpeg(scene(200)), content_type="image/jpeg").status_code == 204
    res = client.post("/api/zone", json={"name": "A4 용지", "prompt": "book", **ROI, "alert_threshold": 35})
    assert res.status_code == 200, res.get_json()
    assert res.get_json()["status"]["level"] == pytest.approx(66.7, abs=2)

    client.post("/frame", data=jpeg(scene(90)), content_type="image/jpeg")
    res = client.post("/api/measure")
    assert res.get_json()["level"] == pytest.approx(30, abs=2)

    st = client.get("/api/status").get_json()
    assert st["alert"]["active"]
    assert st["alert"]["message"] == "A4 용지의 재고가 35% 미만입니다. 추가 보충이 필요합니다."
    assert st["segmenter"]["active"] == "background"
    assert st["history"] and st["events"]

    snap = st["events"]  # 스냅샷 파일 제공 확인
    image = client.get("/api/status").get_json()
    last = client.application.extensions["repo"].last_measurement(st["zone"]["id"])
    assert client.get(f"/snapshots/{last['image_path']}").status_code == 200


def test_upload_and_threshold(client):
    data = {"image": (__import__("io").BytesIO(jpeg(scene(200))), "shelf.jpg")}
    assert client.post("/api/upload", data=data, content_type="multipart/form-data").get_json()["measured"] is False
    client.post("/api/zone", json={"name": "A4 용지", "prompt": "book", **ROI, "alert_threshold": 35})
    res = client.post("/api/zone/threshold", json={"alert_threshold": 80})
    assert res.get_json()["status"]["alert"]["active"]
    assert client.post("/api/zone/threshold", json={"alert_threshold": 150}).status_code == 400
