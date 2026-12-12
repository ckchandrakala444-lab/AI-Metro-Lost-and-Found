import io
from pathlib import Path
from PIL import Image

from config import TestConfig
from app import create_app
from extensions import db
from models import Claim, FaissMapping, FoundItem, Notification, User


def _make_png_bytes(color=(30, 120, 220)) -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_end_to_end_admin_and_passenger_workflows(tmp_path):
    class WorkflowConfig(TestConfig):
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        FAISS_INDEX_PATH = str(tmp_path / "wf.index")
        FAISS_META_PATH = str(tmp_path / "wf_meta.json")
        CLIP_DEVICE = "cpu"

    app = create_app(config_class=WorkflowConfig, init_index=True)
    client = app.test_client()

    # 1. Passenger registers & logs in
    resp = client.post(
        "/register",
        data={
            "name": "Priya Nair",
            "email": "priya@example.com",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Passenger Hub" in resp.data

    # 2. Passenger cannot access admin dashboard
    admin_block = client.get("/admin/dashboard")
    assert admin_block.status_code == 403

    # 3. Passenger saves a search for a blue water bottle
    save_resp = client.post(
        "/api/saved-searches",
        json={
            "search_type": "text",
            "search_query": "Blue square bottle",
            "filters": {"metro_line": "Purple Line"},
        },
    )
    assert save_resp.status_code == 201

    client.post("/logout")

    # 4. Admin logs in and registers a blue item
    login_resp = client.post(
        "/login",
        data={"email": WorkflowConfig.DEFAULT_ADMIN_EMAIL, "password": WorkflowConfig.DEFAULT_ADMIN_PASSWORD},
        follow_redirects=True,
    )
    assert login_resp.status_code == 200
    assert b"Metro Staff Control Center" in login_resp.data

    reg_resp = client.post(
        "/admin/items/register",
        data={
            "item_name": "Blue Bottle",
            "category": "Water Bottles",
            "description": "Bright blue water bottle found on platform",
            "station": "Indiranagar",
            "metro_line": "Purple Line",
            "date_found": "2026-12-12",
            "images": (_make_png_bytes((20, 110, 230)), "blue_bottle.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert reg_resp.status_code == 200

    with app.app_context():
        item = FoundItem.query.filter_by(item_name="Blue Bottle").first()
        assert item is not None
        assert FaissMapping.query.filter_by(item_id=item.id).count() == 1
        assert app.extensions["faiss_service"].total_vectors == 1

        # Clean static uploaded files after checking or keep for search
        item_id = item.id

    # 5. Passenger searches via Text and Image APIs
    client.post("/logout")
    client.post("/login", data={"email": "priya@example.com", "password": "Password123"})

    text_res = client.post("/api/search/text", json={"query": "blue bottle"})
    assert text_res.status_code == 200
    assert len(text_res.get_json()["matches"]) == 1

    img_res = client.post(
        "/api/search/image",
        data={"image": (_make_png_bytes((20, 110, 230)), "query.png")},
        content_type="multipart/form-data",
    )
    assert img_res.status_code == 200
    assert img_res.get_json()["matches"][0]["id"] == item_id

    # Invalid image rejected gracefully
    bad_img = client.post(
        "/api/search/image",
        data={"image": (io.BytesIO(b"not an image"), "fake.png")},
        content_type="multipart/form-data",
    )
    assert bad_img.status_code == 400

    # 6. Passenger submits ownership claim
    claim_res = client.post(
        "/api/claims",
        json={
            "item_id": item_id,
            "ownership_description": "Has my initials PN scratched near the base and a silver cap.",
        },
    )
    assert claim_res.status_code == 201
    claim_id = claim_res.get_json()["claim"]["id"]

    # 7. Admin approves claim -> item marked claimed & removed from active FAISS search
    client.post("/logout")
    client.post(
        "/login",
        data={"email": WorkflowConfig.DEFAULT_ADMIN_EMAIL, "password": WorkflowConfig.DEFAULT_ADMIN_PASSWORD},
    )
    approve_res = client.post(
        f"/admin/claims/{claim_id}/decision",
        data={"decision": "approved"},
        follow_redirects=True,
    )
    assert approve_res.status_code == 200

    with app.app_context():
        updated_item = db.session.get(FoundItem, item_id)
        assert updated_item.status == "claimed"
        assert app.extensions["faiss_service"].total_vectors == 0
        assert FaissMapping.query.count() == 0
        # Passenger received approval notification
        priya = User.query.filter_by(email="priya@example.com").first()
        assert Notification.query.filter_by(user_id=priya.id).count() >= 1

    # Text search after claim returns 0 active matches
    after_claim = client.post("/api/search/text", json={"query": "blue bottle"})
    assert after_claim.status_code == 200
    assert after_claim.get_json()["matches"] == []
