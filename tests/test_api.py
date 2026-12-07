import cv2
import pytest

from app import create_app

from .synthetic import ROI, ROI_LEFT, ROI_RIGHT, scene, two_stacks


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
    res = client.post("/api/zones", json={**ROI, "alert_threshold": 35})
    assert res.status_code == 409


def test_frame_zone_measure_status(client):
    assert client.post("/frame", data=jpeg(scene(200)), content_type="image/jpeg").status_code == 204
    res = client.post("/api/zones", json={"name": "A4 용지", "prompt": "book", **ROI, "alert_threshold": 35})
    assert res.status_code == 200, res.get_json()
    zone = res.get_json()["zone"]
    assert zone["level"] == pytest.approx(66.7, abs=2)

    client.post("/frame", data=jpeg(scene(90)), content_type="image/jpeg")
    res = client.post("/api/measure", json={"zone_id": zone["id"]})
    assert res.get_json()["results"][0]["level"] == pytest.approx(30, abs=2)

    st = client.get("/api/status").get_json()
    assert st["alerts"][0]["message"] == "A4 용지의 재고가 35% 미만입니다. 추가 보충이 필요합니다."
    assert st["zones"][0]["alert_active"] and st["zones"][0]["history"]
    assert st["segmenter"]["active"] == "background"
    assert st["events"][0]["zone_name"] == "A4 용지"
    assert st["today"]["decrease"] == 1 and st["last_measured_at"]

    last = client.application.extensions["repo"].last_measurement(zone["id"])
    assert client.get(f"/snapshots/{last['image_path']}").status_code == 200


def test_two_zones_measure_all_and_delete(client):
    client.post("/frame", data=jpeg(two_stacks(200, 120)), content_type="image/jpeg")
    a = client.post("/api/zones", json={"name": "A4 용지", "prompt": "book", **ROI_LEFT, "alert_threshold": 35})
    b = client.post("/api/zones", json={"name": "종이컵", "prompt": "box", **ROI_RIGHT, "alert_threshold": 50})
    assert a.status_code == 200 and b.status_code == 200
    res = client.post("/api/measure", json={}).get_json()
    assert sorted(r["name"] for r in res["results"]) == ["A4 용지", "종이컵"]
    st = client.get("/api/status").get_json()
    assert [al["zone_id"] for al in st["alerts"]] == [b.get_json()["zone"]["id"]]

    assert client.delete(f"/api/zones/{b.get_json()['zone']['id']}").status_code == 200
    assert len(client.get("/api/status").get_json()["zones"]) == 1
    assert client.delete("/api/zones/9999").status_code == 404

    zid = a.get_json()["zone"]["id"]
    res = client.put(f"/api/zones/{zid}/rect", json={**ROI_LEFT, "y": ROI_LEFT["y"] + 10, "h": ROI_LEFT["h"] - 10})
    assert res.status_code == 200 and res.get_json()["zone"]["y"] == ROI_LEFT["y"] + 10
    assert client.put("/api/zones/9999/rect", json=ROI_LEFT).status_code == 404

    assert client.delete("/api/zones").get_json()["removed"] == 1
    assert client.get("/api/status").get_json()["zones"] == []


def test_upload_and_threshold(client):
    data = {"image": (__import__("io").BytesIO(jpeg(scene(200))), "shelf.jpg")}
    assert client.post("/api/upload", data=data, content_type="multipart/form-data").get_json()["measured"] is False
    zid = client.post("/api/zones", json={"name": "A4 용지", "prompt": "book", **ROI, "alert_threshold": 35}).get_json()["zone"]["id"]
    res = client.patch(f"/api/zones/{zid}", json={"alert_threshold": 80})
    assert res.get_json()["zone"]["alert_active"]
    assert client.patch(f"/api/zones/{zid}", json={"alert_threshold": 150}).status_code == 400
    assert client.patch("/api/zones/9999", json={"alert_threshold": 40}).status_code == 404


def test_ledger_api(client):
    client.post("/frame", data=jpeg(scene(180)), content_type="image/jpeg")
    zone = client.post(
        "/api/zones", json={"name": "A4 용지", "prompt": "book", **ROI, "alert_threshold": 15, "capacity": 10}
    ).get_json()["zone"]
    assert zone["ledger"]["state"] == "unset" and zone["ledger"]["observed_qty"] == 6
    zid = zone["id"]

    res = client.post(f"/api/zones/{zid}/ledger", json={"kind": "set", "qty": 9})
    assert res.status_code == 200 and res.get_json()["zone"]["ledger"]["book_qty"] == 9
    assert client.post(f"/api/zones/{zid}/ledger", json={"kind": "out", "qty": 99}).status_code == 400
    assert client.post("/api/zones/9999/ledger", json={"kind": "in", "qty": 1}).status_code == 404

    st = client.get("/api/status").get_json()  # 기본 유예 60초 → 아직 확인 중
    assert st["zones"][0]["ledger"]["state"] == "pending" and st["mismatches"] == []

    client.post(f"/api/zones/{zid}/ledger", json={"kind": "adjust"})
    txns = client.get(f"/api/zones/{zid}/transactions").get_json()["transactions"]
    assert [t["kind"] for t in txns] == ["adjust", "set"]

    res = client.patch(f"/api/zones/{zid}", json={"capacity": 12, "tolerance": 2})
    assert res.get_json()["zone"]["capacity"] == 12 and res.get_json()["zone"]["tolerance"] == 2
    assert client.patch(f"/api/zones/{zid}", json={}).status_code == 400


def test_ledger_start_api(client):
    client.post("/frame", data=jpeg(scene(180)), content_type="image/jpeg")
    zone = client.post("/api/zones", json={"name": "A4 용지", "prompt": "book", **ROI, "alert_threshold": 15}).get_json()["zone"]
    zid = zone["id"]
    assert zone["ledger"]["state"] == "off" and zone["capacity"] is None

    res = client.post(f"/api/zones/{zid}/ledger/start", json={"capacity": 10, "book_qty": 6, "tolerance": 1})
    body = res.get_json()["zone"]
    assert res.status_code == 200 and body["capacity"] == 10 and body["ledger"]["book_qty"] == 6
    assert body["ledger"]["state"] in ("match", "waiting")

    for bad in ({"capacity": 0, "book_qty": 1}, {"capacity": 10, "book_qty": -1}, {"capacity": 10}, {"capacity": 10, "book_qty": 1, "tolerance": 100}, {"capacity": "x", "book_qty": 1}):
        res = client.post(f"/api/zones/{zid}/ledger/start", json=bad)
        assert res.status_code == 400 and res.get_json()["error"], bad
    assert client.post("/api/zones/9999/ledger/start", json={"capacity": 10, "book_qty": 1}).status_code == 404

    txns = client.get(f"/api/zones/{zid}/transactions").get_json()["transactions"]
    assert [t["kind"] for t in txns] == ["open"] and txns[0]["book_after"] == 6

    off = client.patch(f"/api/zones/{zid}", json={"capacity": None}).get_json()["zone"]  # 장부 끄기
    assert off["ledger"]["state"] == "off"
