"""
test_analysis.py — Comprehensive Test Suite for Prediction & Forensic History API.

Validates:
1. Real ML model inference on JPEG & PNG images
2. Multi-layer security validation (magic bytes, corrupt headers, empty files)
3. 503 Model Unavailable handling
4. History pagination, filtering, and strict user isolation
5. Object-level access control (403 Forbidden for non-owners on GET/DELETE/Image)
6. File cleanup on analysis deletion
"""

import io
from pathlib import Path
import pytest
from flask import current_app

from backend.app.models.analysis import AnalysisHistory
from backend.app.extensions import db


def test_predict_valid_jpeg(authenticated_client, dummy_jpeg_bytes):
    """Verifies that an authentic JPEG upload returns 200, valid classification, and disclaimer."""
    data = {"image": (io.BytesIO(dummy_jpeg_bytes), "sample_photo.jpg", "image/jpeg")}
    response = authenticated_client.post(
        "/api/analysis/predict",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert "Analysis complete" in payload["message"]

    res_data = payload["data"]
    assert res_data["prediction"] in ["REAL", "FAKE", "UNCERTAIN"]
    assert 0.0 <= res_data["confidence"] <= 1.0
    assert res_data["filename_display"] == "sample_photo.jpg"
    assert res_data["metadata"]["format"] == "JPEG"
    assert "dimensions" in res_data["metadata"]
    assert res_data["processing_time_ms"] >= 0

    # Verify database persistence
    with authenticated_client.application.app_context():
        record = db.session.get(AnalysisHistory, res_data["id"])
        assert record is not None
        assert record.prediction == res_data["prediction"]


def test_predict_valid_png(authenticated_client, dummy_png_bytes):
    """Verifies that an authentic PNG upload returns 200 and format='PNG'."""
    data = {"image": (io.BytesIO(dummy_png_bytes), "graphic.png", "image/png")}
    response = authenticated_client.post(
        "/api/analysis/predict",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["data"]["metadata"]["format"] == "PNG"


def test_predict_missing_file_in_form(authenticated_client):
    """Verifies 400 Bad Request when form contains no 'image' key."""
    response = authenticated_client.post(
        "/api/analysis/predict",
        data={},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "No image file provided" in payload["message"]


def test_predict_empty_filename(authenticated_client):
    """Verifies 400 Bad Request when uploaded file has an empty filename."""
    data = {"image": (io.BytesIO(b""), "", "image/jpeg")}
    response = authenticated_client.post(
        "/api/analysis/predict",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "No selected file" in payload["message"]


def test_predict_magic_bytes_invalid(authenticated_client):
    """Verifies 400 Bad Request when file with .jpg extension contains non-image data."""
    fake_data = b"This is a plain text file pretending to be a JPG."
    data = {"image": (io.BytesIO(fake_data), "fake.jpg", "image/jpeg")}
    response = authenticated_client.post(
        "/api/analysis/predict",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "Invalid file format" in payload["message"]


def test_predict_corrupt_image_bytes(authenticated_client):
    """Verifies 400 Bad Request when file has JPEG magic bytes but corrupt image structure."""
    # JPEG header followed by broken image stream
    corrupt_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00TRUNCATED_GARBAGE"
    data = {"image": (io.BytesIO(corrupt_jpeg), "corrupt.jpg", "image/jpeg")}
    response = authenticated_client.post(
        "/api/analysis/predict",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "Corrupted or malformed" in payload["message"]


def test_predict_unauthenticated(client, dummy_jpeg_bytes):
    """Verifies 401 Unauthorized when not logged in."""
    data = {"image": (io.BytesIO(dummy_jpeg_bytes), "test.jpg", "image/jpeg")}
    response = client.post(
        "/api/analysis/predict",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 401
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "Authentication required" in payload["message"]


def test_predict_missing_model_returns_503(app, authenticated_client, dummy_jpeg_bytes, monkeypatch):
    """Verifies that missing model weights return HTTP 503 Service Unavailable."""
    # Point model path to non-existent location
    monkeypatch.setitem(app.config, "MODEL_PATH", "non_existent_model_file.keras")
    
    # Invalidate classifier singleton to force reload attempt
    from ml.scripts import inference
    inference._classifier_instance = None

    data = {"image": (io.BytesIO(dummy_jpeg_bytes), "test.jpg", "image/jpeg")}
    response = authenticated_client.post(
        "/api/analysis/predict",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "unavailable" in payload["message"].lower()

    # Reset classifier singleton
    inference._classifier_instance = None


def test_get_history_pagination(authenticated_client, create_test_user):
    """Verifies GET /api/analysis/history pagination structure and metadata."""
    with authenticated_client.application.app_context():
        for i in range(5):
            rec = AnalysisHistory(
                user_id=create_test_user.id,
                prediction="REAL" if i % 2 == 0 else "FAKE",
                confidence=0.85,
                filename_display=f"img_{i}.jpg",
                filename_stored=f"stored_{i}.jpg",
                file_size_bytes=1000,
                image_format="JPEG",
                image_width=200,
                image_height=200,
                image_mode="RGB",
            )
            db.session.add(rec)
        db.session.commit()

    # Query page 1 with per_page 2
    response = authenticated_client.get("/api/analysis/history?page=1&per_page=2")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert len(payload["data"]["items"]) == 2
    assert payload["data"]["total"] == 5
    assert payload["data"]["pages"] == 3
    assert payload["data"]["page"] == 1


def test_get_history_user_isolation(authenticated_client, second_client, create_test_user, second_user):
    """Verifies User A cannot see User B's history records (strict isolation)."""
    with authenticated_client.application.app_context():
        rec = AnalysisHistory(
            user_id=create_test_user.id,
            prediction="FAKE",
            confidence=0.95,
            filename_display="private_user1.jpg",
            filename_stored="uuid1.jpg",
            file_size_bytes=1000,
            image_format="JPEG",
            image_width=200,
            image_height=200,
            image_mode="RGB",
        )
        db.session.add(rec)
        db.session.commit()

    # User 1 sees 1 item
    r1 = authenticated_client.get("/api/analysis/history")
    assert r1.get_json()["data"]["total"] == 1

    # User 2 sees 0 items
    r2 = second_client.get("/api/analysis/history")
    assert r2.get_json()["data"]["total"] == 0


def test_get_history_detail_owner_and_forbidden(authenticated_client, second_client, create_test_user):
    """Verifies that record detail is accessible to owner (200) and returns 403 to other users."""
    with authenticated_client.application.app_context():
        rec = AnalysisHistory(
            user_id=create_test_user.id,
            prediction="REAL",
            confidence=0.91,
            filename_display="test_detail.jpg",
            filename_stored="uuid_detail.jpg",
            file_size_bytes=1000,
            image_format="JPEG",
            image_width=640,
            image_height=480,
            image_mode="RGB",
        )
        db.session.add(rec)
        db.session.commit()
        record_id = rec.id

    # Owner access -> 200
    r_owner = authenticated_client.get(f"/api/analysis/history/{record_id}")
    assert r_owner.status_code == 200
    detail = r_owner.get_json()["data"]
    assert detail["filename_display"] == "test_detail.jpg"
    assert detail["filename_stored"] == "uuid_detail.jpg"

    # Non-owner access -> 403
    r_other = second_client.get(f"/api/analysis/history/{record_id}")
    assert r_other.status_code == 403
    assert "Forbidden" in r_other.get_json()["message"]

    # Non-existent ID -> 404
    r_notfound = authenticated_client.get("/api/analysis/history/99999")
    assert r_notfound.status_code == 404


def test_delete_history_record_owner_and_forbidden(authenticated_client, second_client, create_test_user):
    """Verifies record deletion removes DB row and disk files for owner, rejects non-owner with 403."""
    upload_dir = Path(authenticated_client.application.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_file = upload_dir / "to_delete.jpg"
    stored_file.write_bytes(b"dummy image content")

    with authenticated_client.application.app_context():
        rec = AnalysisHistory(
            user_id=create_test_user.id,
            prediction="UNCERTAIN",
            confidence=0.50,
            filename_display="to_delete.jpg",
            filename_stored="to_delete.jpg",
            file_size_bytes=19,
            image_format="JPEG",
            image_width=100,
            image_height=100,
            image_mode="RGB",
        )
        db.session.add(rec)
        db.session.commit()
        record_id = rec.id

    # Non-owner cannot delete -> 403
    r_fail = second_client.delete(f"/api/analysis/history/{record_id}")
    assert r_fail.status_code == 403
    assert stored_file.exists()

    # Owner can delete -> 200
    r_ok = authenticated_client.delete(f"/api/analysis/history/{record_id}")
    assert r_ok.status_code == 200
    assert not stored_file.exists()

    # Verify removed from database
    with authenticated_client.application.app_context():
        assert db.session.get(AnalysisHistory, record_id) is None


def test_serve_image_owner_and_forbidden(authenticated_client, second_client, create_test_user):
    """Verifies secure serving of images: 200 for owner, 403 for other user, 404 if missing."""
    upload_dir = Path(authenticated_client.application.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    img_name = "test_serve.jpg"
    (upload_dir / img_name).write_bytes(b"image data content")

    with authenticated_client.application.app_context():
        rec = AnalysisHistory(
            user_id=create_test_user.id,
            prediction="REAL",
            confidence=0.99,
            filename_display="original.jpg",
            filename_stored=img_name,
            file_size_bytes=18,
            image_format="JPEG",
            image_width=50,
            image_height=50,
            image_mode="RGB",
        )
        db.session.add(rec)
        db.session.commit()

    # Owner -> 200
    r_owner = authenticated_client.get(f"/api/analysis/image/{img_name}")
    assert r_owner.status_code == 200

    # Non-owner -> 403
    r_other = second_client.get(f"/api/analysis/image/{img_name}")
    assert r_other.status_code == 403

    # Non-existent -> 404
    r_none = authenticated_client.get("/api/analysis/image/non_existent.jpg")
    assert r_none.status_code == 404


def test_predict_genuine_and_faceswap_real_samples(authenticated_client):
    """Tests end-to-end prediction, Grad-CAM, and disclaimer on real genuine & face-swapped test images."""
    test_real_dir = Path("ml/data/faceswap/test/REAL")
    test_fake_dir = Path("ml/data/faceswap/test/FAKE")
    if not test_real_dir.is_dir() or not test_fake_dir.is_dir():
        pytest.skip("Face-swap test dataset not present")

    real_sample = next(test_real_dir.glob("*.jpg"))
    fake_sample = next(test_fake_dir.glob("*.jpg"))

    # 1. Test genuine face upload
    with open(real_sample, "rb") as f:
        r_real = authenticated_client.post(
            "/api/analysis/predict",
            data={"image": (io.BytesIO(f.read()), real_sample.name, "image/jpeg")},
            content_type="multipart/form-data",
        )
    assert r_real.status_code == 200
    d_real = r_real.get_json()["data"]
    assert d_real["prediction"] in ["REAL", "FAKE", "UNCERTAIN"]
    assert d_real["prediction_label"] in ["NO SUPPORTED MANIPULATION DETECTED", "FACE-SWAP INDICATORS DETECTED", "INCONCLUSIVE"]
    assert "face-swap" in d_real["scope_disclaimer"].lower()
    assert "future work" in d_real["scope_disclaimer"].lower()
    assert d_real["model_version"] == "v2_exp_c"
    assert d_real["reliability_status"] in ["SUPPORTED", "UNCERTAIN", "LOW_QUALITY", "OUT_OF_SCOPE"]
    assert d_real["gradcam_path"] is not None

    # Verify Grad-CAM image is accessible and non-empty
    r_cam = authenticated_client.get(f"/api/analysis/image/{d_real['gradcam_path']}")
    assert r_cam.status_code == 200
    assert len(r_cam.data) > 2000

    # 2. Test face-swapped upload
    with open(fake_sample, "rb") as f:
        r_fake = authenticated_client.post(
            "/api/analysis/predict",
            data={"image": (io.BytesIO(f.read()), fake_sample.name, "image/jpeg")},
            content_type="multipart/form-data",
        )
    assert r_fake.status_code == 200
    d_fake = r_fake.get_json()["data"]
    assert d_fake["prediction"] in ["REAL", "FAKE", "UNCERTAIN"]
    assert d_fake["prediction_label"] in ["NO SUPPORTED MANIPULATION DETECTED", "FACE-SWAP INDICATORS DETECTED", "INCONCLUSIVE"]
    assert 0.0 <= d_fake["confidence"] <= 1.0


def test_predict_unclear_noise_image(authenticated_client):
    """Verifies graceful prediction & Grad-CAM output on a blurry/unclear synthetic image."""
    from PIL import Image, ImageFilter
    import numpy as np

    # Create a blurred, ambiguous low-detail portrait-like blob
    rng = np.random.default_rng(42)
    arr = rng.integers(80, 160, size=(224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=6))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    r = authenticated_client.post(
        "/api/analysis/predict",
        data={"image": (buf, "unclear_blur.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["prediction"] in ["REAL", "FAKE", "UNCERTAIN"]
    assert d["prediction_label"] in ["NO SUPPORTED MANIPULATION DETECTED", "FACE-SWAP INDICATORS DETECTED", "INCONCLUSIVE"]
    assert 0.0 <= d["confidence"] <= 1.0
