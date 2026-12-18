"""End-to-end and edge-case tests for the Find 2 Gether Python/FastAPI backend."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from face_rec.config import get_settings as get_face_settings
from face_rec.detector_embedder import InsightFaceEngine
from face_rec.index import l2_normalize
from face_rec.service import DetectedFace, infer_identity_from_path
from find2gether.app import create_app
from find2gether.config import AppSettings

TEST_JWT_SECRET = "test-secret-key-at-least-32-bytes-long-for-hs256"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DeterministicFaceEngine:
    """Reproducible FaceEngine mapping image mean pixel intensity to a 512-d unit vector."""

    def analyze(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        mean_val = int(np.mean(image_bgr))
        if mean_val == 0:
            return []  # Pure-black image simulates no face detected
        rng = np.random.default_rng(mean_val)
        emb = l2_normalize(rng.standard_normal(512).astype(np.float32))
        h, w = image_bgr.shape[:2]
        return [
            DetectedFace(
                bbox=(8.0, 8.0, float(w - 8), float(h - 8)),
                det_score=0.95,
                embedding=emb,
            )
        ]


def _make_jpeg_bytes(fill_value: int) -> bytes:
    img = np.full((64, 64, 3), fill_value, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _build_test_client(tmp_path: Path, real_onnx: bool = False) -> TestClient:
    settings = AppSettings(
        database_url=f"sqlite:///{(tmp_path / 'test_f2g.db').as_posix()}",
        upload_dir=tmp_path / "uploads",
        jwt_secret=TEST_JWT_SECRET,
        ai_min_similarity=0.30,
    )
    engine = (
        InsightFaceEngine(get_face_settings())
        if real_onnx
        else DeterministicFaceEngine()
    )
    app = create_app(settings=settings, face_engine=engine)
    return TestClient(app)


def test_infer_identity_helper() -> None:
    assert infer_identity_from_path(Path("waqar_test4.jpg")) == "waqar"
    assert infer_identity_from_path(Path("local_emron.jpg")) == "emron"


def test_auth_lifecycle_long_passwords_and_errors(tmp_path: Path) -> None:
    with _build_test_client(tmp_path) as client:
        # Health + security headers check
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["x-frame-options"] == "DENY"

        # Unauthenticated /me -> 401 with unified { error, code }
        unauth = client.get("/api/auth/me")
        assert unauth.status_code == 401
        assert unauth.json()["code"] == "AUTH_REQUIRED"

        # Bad JWT -> 401
        bad_jwt = client.get("/api/auth/me", headers={"Authorization": "Bearer invalid.token.here"})
        assert bad_jwt.status_code == 401
        assert bad_jwt.json()["code"] == "INVALID_TOKEN"

        # Signup with >72 byte password (verifies bcrypt SHA-256 pre-hash handles long passwords)
        long_password = "P" * 100 + "123!@#"
        signup = client.post(
            "/api/auth/signup",
            json={
                "name": "Waqar Ahmed",
                "email": "Waqar@Example.com",
                "city": "Karachi",
                "password": long_password,
            },
        )
        assert signup.status_code == 201
        body = signup.json()
        assert body["user"]["email"] == "waqar@example.com"
        assert body["user"]["verified"] is False
        token = body["token"]
        ver_token = body["verificationToken"]
        headers = {"Authorization": f"Bearer {token}"}

        # Duplicate email (case-insensitive) -> 409
        dup = client.post(
            "/api/auth/signup",
            json={
                "name": "Waqar 2",
                "email": "waqar@example.com",
                "city": "Karachi",
                "password": long_password,
            },
        )
        assert dup.status_code == 409
        assert dup.json()["code"] == "EMAIL_ALREADY_EXISTS"

        # Verify email
        verify = client.post("/api/auth/verify-email", json={"token": ver_token})
        assert verify.status_code == 200
        assert verify.json()["verified"] is True

        # Update profile & check /me
        patch = client.patch(
            "/api/auth/profile",
            headers=headers,
            json={"phone": "+92-300-1234567", "city": "Lahore"},
        )
        assert patch.status_code == 200
        assert patch.json()["phone"] == "+92-300-1234567"
        assert patch.json()["city"] == "Lahore"

        # Forgot + Reset password
        forgot = client.post("/api/auth/forgot-password", json={"email": "waqar@example.com"})
        assert forgot.status_code == 200
        reset_token = forgot.json()["resetToken"]
        assert reset_token

        reset = client.post(
            "/api/auth/reset-password",
            json={"token": reset_token, "password": "newpassword456"},
        )
        assert reset.status_code == 200

        # Login with new password
        login = client.post(
            "/api/auth/login",
            json={"email": "waqar@example.com", "password": "newpassword456"},
        )
        assert login.status_code == 200
        assert "token" in login.json()


def test_uploads_cases_tips_permissions_pagination_and_ai_match(tmp_path: Path) -> None:
    with _build_test_client(tmp_path) as client:
        # User 1 (owner) & User 2 (non-owner)
        u1 = client.post(
            "/api/auth/signup",
            json={"name": "Amina Khan", "email": "amina@example.com", "city": "Karachi", "password": "password123"},
        )
        u2 = client.post(
            "/api/auth/signup",
            json={"name": "Bilal Raza", "email": "bilal@example.com", "city": "Lahore", "password": "password123"},
        )
        h1 = {"Authorization": f"Bearer {u1.json()['token']}"}
        h2 = {"Authorization": f"Bearer {u2.json()['token']}"}

        # Upload edge cases: bad MIME, corrupted bytes, no face
        assert client.post(
            "/api/uploads/image",
            files={"file": ("note.txt", b"hello", "text/plain")},
        ).status_code == 400
        assert client.post(
            "/api/uploads/image",
            files={"file": ("corrupt.jpg", b"not-a-jpeg", "image/jpeg")},
        ).status_code == 400
        assert client.post(
            "/api/uploads/image",
            files={"file": ("black.jpg", _make_jpeg_bytes(0), "image/jpeg")},
        ).status_code == 422

        # Upload valid face image (intensity=120)
        up1 = client.post(
            "/api/uploads/image",
            files={"file": ("child1.jpg", _make_jpeg_bytes(120), "image/jpeg")},
        )
        assert up1.status_code == 200
        image_url_1 = up1.json()["imageUrl"]

        # Create missing case
        c1 = client.post(
            "/api/cases",
            headers=h1,
            json={
                "type": "missing",
                "status": "urgent",
                "fullName": "Zain Ali",
                "age": 8,
                "gender": "Male",
                "city": "Karachi",
                "area": "Gulshan-e-Iqbal",
                "lastSeenLocation": "Near Disco Bakery",
                "dateIncident": "2026-12-15",
                "imageUrl": image_url_1,
                "description": "Wearing blue school uniform.",
                "contactName": "Amina Khan",
                "contactPhone": "03001112233",
                "contactRelation": "Mother",
            },
        )
        assert c1.status_code == 201
        case1 = c1.json()["case"]
        assert c1.json()["faceIndexed"] is True

        # Create unidentified found case (intensity=200)
        up2 = client.post(
            "/api/uploads/image",
            files={"file": ("found1.jpg", _make_jpeg_bytes(200), "image/jpeg")},
        )
        c2 = client.post(
            "/api/cases",
            headers=h1,
            json={
                "type": "found",
                "status": "pending",
                "isUnidentified": True,
                "age": 10,
                "gender": "Female",
                "city": "Lahore",
                "area": "Model Town",
                "lastSeenLocation": "Model Town Park",
                "dateIncident": "2026-12-16",
                "imageUrl": up2.json()["imageUrl"],
                "description": "Found near park gate.",
                "contactName": "Edhi Center",
                "contactPhone": "042115",
            },
        )
        assert c2.status_code == 201
        case2 = c2.json()["case"]
        assert case2["fullName"] == "Unidentified Female"

        # Pagination + total count
        paged = client.get("/api/cases", params={"limit": 1, "offset": 0})
        assert paged.status_code == 200
        assert paged.json()["total"] == 2
        assert len(paged.json()["cases"]) == 1

        # Non-owner forbidden on PATCH, DELETE, GET tips
        assert client.patch(f"/api/cases/{case1['id']}", headers=h2, json={"status": "resolved"}).status_code == 403
        assert client.delete(f"/api/cases/{case1['id']}", headers=h2).status_code == 403
        assert client.get(f"/api/cases/{case1['id']}/tips", headers=h2).status_code == 403

        # Submit sighting tip + owner retrieves tips
        assert client.post(
            f"/api/cases/{case1['id']}/tips",
            json={"message": "Spotted near NIPA chowrangi.", "phone": "03112223344"},
        ).status_code == 201
        tips = client.get(f"/api/cases/{case1['id']}/tips", headers=h1)
        assert tips.status_code == 200
        assert len(tips.json()["tips"]) == 1
        assert "NIPA" in tips.json()["tips"][0]["message"]

        # Security check: AI match must reject arbitrary local file path (no LFI)
        lfi_attempt = client.post(
            "/api/ai/match",
            json={"imageUrl": str(PROJECT_ROOT / "requirements.txt")},
        )
        assert lfi_attempt.status_code == 400
        assert lfi_attempt.json()["code"] == "IMAGE_UNREADABLE"

        # AI Match via multipart & JSON
        m_file = client.post(
            "/api/ai/match",
            files={"file": ("query.jpg", _make_jpeg_bytes(120), "image/jpeg")},
        )
        assert m_file.status_code == 200
        assert m_file.json()["matches"][0]["caseRecord"]["id"] == case1["id"]

        m_json = client.post("/api/ai/match", json={"imageUrl": image_url_1})
        assert m_json.status_code == 200
        assert m_json.json()["matches"][0]["caseRecord"]["id"] == case1["id"]

        # Owner deletes case2 -> 200, then 404 on fetch
        assert client.delete(f"/api/cases/{case2['id']}", headers=h1).status_code == 200
        assert client.get(f"/api/cases/{case2['id']}").status_code == 404


def test_real_onnx_end_to_end_match(tmp_path: Path) -> None:
    """Real end-to-end test using SCRFD-10G + ArcFace ONNX models on real photos."""
    waqar_ref = PROJECT_ROOT / "Database_of_Images" / "waqar.jpg"
    obama_ref = PROJECT_ROOT / "Database_of_Images" / "obama.jpg"
    waqar_query = PROJECT_ROOT / "Test_database" / "waqar_test.jpg"
    if not (waqar_ref.exists() and obama_ref.exists() and waqar_query.exists()):
        pytest.skip("Sample image datasets not present.")

    with _build_test_client(tmp_path, real_onnx=True) as client:
        signup = client.post(
            "/api/auth/signup",
            json={"name": "Tester", "email": "real@example.com", "city": "Karachi", "password": "password123"},
        )
        headers = {"Authorization": f"Bearer {signup.json()['token']}"}

        # Upload & create case for Waqar
        up_w = client.post(
            "/api/uploads/image",
            files={"file": ("waqar.jpg", waqar_ref.read_bytes(), "image/jpeg")},
        )
        assert up_w.status_code == 200
        assert up_w.json()["faceDetected"] is True

        c_w = client.post(
            "/api/cases",
            headers=headers,
            json={
                "type": "missing",
                "status": "urgent",
                "fullName": "Waqar Ahmed",
                "age": 24,
                "gender": "Male",
                "city": "Karachi",
                "area": "Clifton",
                "lastSeenLocation": "Clifton Block 5",
                "dateIncident": "2026-12-10",
                "imageUrl": up_w.json()["imageUrl"],
                "description": "Missing person test case.",
                "contactName": "Family",
                "contactPhone": "03000000000",
            },
        )
        assert c_w.status_code == 201
        assert c_w.json()["faceIndexed"] is True

        # Upload & create distractor case for Obama
        up_o = client.post(
            "/api/uploads/image",
            files={"file": ("obama.jpg", obama_ref.read_bytes(), "image/jpeg")},
        )
        assert up_o.status_code == 200
        c_o = client.post(
            "/api/cases",
            headers=headers,
            json={
                "type": "missing",
                "status": "pending",
                "fullName": "Barack Obama",
                "age": 60,
                "gender": "Male",
                "city": "Islamabad",
                "area": "F-7",
                "lastSeenLocation": "Jinnah Super",
                "dateIncident": "2026-12-11",
                "imageUrl": up_o.json()["imageUrl"],
                "description": "Distractor case.",
                "contactName": "Contact",
                "contactPhone": "03001111111",
            },
        )
        assert c_o.status_code == 201

        # Match query photo of Waqar -> must match Waqar as #1 with high similarity!
        match_resp = client.post(
            "/api/ai/match",
            files={"file": ("waqar_test.jpg", waqar_query.read_bytes(), "image/jpeg")},
        )
        assert match_resp.status_code == 200
        matches = match_resp.json()["matches"]
        assert len(matches) == 1  # Obama rejected below threshold
        assert matches[0]["caseRecord"]["fullName"] == "Waqar Ahmed"
        assert matches[0]["similarityScore"] >= 85.0
