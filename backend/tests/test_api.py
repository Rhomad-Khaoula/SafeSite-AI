from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.models import Alert, Analysis, Site, User
from app.services import storage
from app.services.safety_analysis import associate_equipment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_IMAGE = PROJECT_ROOT / "data" / "PPE-Dataset-source" / "_imported" / "test" / "images" / "000005_jpg.rf.96e9379ccae638140c4a90fc4b700a2b.jpg"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_db() -> Generator[Session, None, None]:
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr(storage, "STORAGE_DIR", tmp_path / "storage")
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


def test_health_and_model_info(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "service": "safesite-api", "database": "connected"}
    model = client.get("/api/model/info")
    assert model.status_code == 200
    assert set(model.json()["classes"]) == {"Person", "Hardhat", "Safety Vest"}


def test_spatial_association_is_conservative() -> None:
    person = {"class_name": "Person", "confidence": 0.91, "bbox_xyxy": [0, 0, 100, 200]}
    helmet = {"class_name": "Hardhat", "confidence": 0.89, "bbox_xyxy": [35, 4, 65, 36]}
    vest = {"class_name": "Safety Vest", "confidence": 0.88, "bbox_xyxy": [25, 70, 75, 145]}
    assert associate_equipment([person, helmet, vest])[0]["status"] == "conforme"
    uncertain = associate_equipment([person, helmet])[0]
    assert uncertain["status"] == "a_verifier"
    assert "Safety Vest" in uncertain["reason"]


def test_authenticated_image_sites_alerts_tracking_history_and_reports(client: TestClient) -> None:
    assert TEST_IMAGE.is_file()
    assert client.get("/api/sites").status_code == 401
    assert client.get("/api/auth/setup-status").json() == {"admin_exists": False}
    admin = client.post("/api/auth/bootstrap", json={"email": "admin@safesite.local", "display_name": "Administrateur test", "password": "PPE-Project-Test-Password-42"})
    assert admin.status_code == 201
    token = admin.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.post("/api/auth/bootstrap", json={"email": "other@safesite.local", "display_name": "Second admin", "password": "Another-Project-Password-24"}).status_code == 409
    assert client.post("/api/auth/login", json={"email": "admin@safesite.local", "password": "Wrong-Password-42"}).status_code == 401

    created = client.post("/api/sites", headers=headers, json={"name": "Chantier test", "address": "Local", "description": "Données temporaires de test"})
    assert created.status_code == 201
    site_id = created.json()["id"]
    assert client.get("/api/sites", headers=headers).json()[0]["name"] == "Chantier test"
    operator_response = client.post("/api/auth/users", headers=headers, json={"email": "operator@safesite.local", "display_name": "Opérateur test", "password": "Operator-Project-Password-24", "role": "operator"})
    assert operator_response.status_code == 201
    operator_token = operator_response.json()["access_token"] if "access_token" in operator_response.json() else None
    operator_login = client.post("/api/auth/login", json={"email": "operator@safesite.local", "password": "Operator-Project-Password-24"})
    assert operator_login.status_code == 200
    operator_headers = {"Authorization": f"Bearer {operator_login.json()['access_token']}"}
    assert client.post("/api/sites", headers=operator_headers, json={"name": "Interdit"}).status_code == 403

    payload = TEST_IMAGE.read_bytes()
    response = client.post("/api/detection/image", headers=headers, data={"confidence": 0.25, "image_size": 416, "site_id": site_id}, files={"file": (TEST_IMAGE.name, payload, "image/jpeg")})
    assert response.status_code == 200, response.text
    detected = response.json()
    assert set(detected["counts_by_class"]) == {"Person", "Hardhat", "Safety Vest"}
    assert detected["detection_count"] == len(detected["detections"])
    assert detected["annotated_image_base64"]
    assert detected["analysis_id"] > 0
    assert detected["assessments"]

    histories = client.get("/api/history", headers=headers).json()
    assert len(histories) == 1 and histories[0]["media_type"] == "image"
    annotated = client.get(f"/api/history/{detected['analysis_id']}/annotated", headers=headers)
    assert annotated.status_code == 200 and annotated.content.startswith(b"\xff\xd8")
    alerts = client.get("/api/alerts?status_filter=pending", headers=headers)
    assert alerts.status_code == 200 and alerts.json()
    alert_id = alerts.json()[0]["id"]
    assert client.patch(f"/api/alerts/{alert_id}/verify", headers=headers).json()["status"] == "verified"

    summary = client.get("/api/dashboard/summary", headers=headers).json()
    assert summary["analysis_count"] == 1
    assert summary["detection_count"] == detected["detection_count"]
    assert summary["by_class"] == detected["counts_by_class"]
    csv = client.get("/api/reports/analyses.csv", headers=headers)
    pdf = client.get("/api/reports/analyses.pdf", headers=headers)
    assert csv.status_code == 200 and b"Safety Vest" in csv.content
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")

    updated = client.patch(f"/api/sites/{site_id}", headers=headers, json={"name": "Chantier renomme"})
    assert updated.status_code == 200 and updated.json()["name"] == "Chantier renomme"
    assert client.delete(f"/api/sites/{site_id}", headers=headers).status_code == 409
    unused_site = client.post("/api/sites", headers=headers, json={"name": "Site jetable"}).json()
    assert client.delete(f"/api/sites/{unused_site['id']}", headers=headers).status_code == 204

    session = client.post("/api/camera/sessions", headers=headers, json={"site_id": site_id, "confidence": 0.25, "image_size": 416})
    assert session.status_code == 201, session.text
    session_id = session.json()["session_id"]
    frame1 = client.post(f"/api/camera/sessions/{session_id}/frame", headers=headers, files={"file": ("webcam-frame.jpg", payload, "image/jpeg")})
    assert frame1.status_code == 200, frame1.text
    first_count = frame1.json()["unique_persons"]
    frame2 = client.post(f"/api/camera/sessions/{session_id}/frame", headers=headers, files={"file": ("webcam-frame.jpg", payload, "image/jpeg")})
    assert frame2.status_code == 200
    assert frame2.json()["unique_persons"] <= first_count
    assert all(item["class_name"] in {"Person", "Hardhat", "Safety Vest"} for item in frame2.json()["detections"])
    stopped = client.post(f"/api/camera/sessions/{session_id}/stop", headers=headers)
    assert stopped.status_code == 200 and stopped.json()["status"] == "completed"
    assert client.get("/api/history", headers=headers).json()[0]["media_type"] == "camera"

    deactivated = client.patch("/api/auth/users/2/active?active=false", headers=headers)
    assert deactivated.status_code == 200
    assert client.get("/api/auth/me", headers=operator_headers).status_code == 401