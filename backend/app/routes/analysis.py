"""
analysis.py — Analysis and Image Prediction Blueprint for ImageGuard.

Handles image upload, multi-layer validation, ML classification via MobileNetV2,
Grad-CAM explainability, and historical audit management.
"""

import time
import uuid
from pathlib import Path
from typing import Optional

from flask import Blueprint, request, current_app, send_from_directory
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from PIL import Image

from backend.app.extensions import db, limiter
from backend.app.models.analysis import AnalysisHistory
from backend.app.utils.responses import success_response, error_response
from backend.app.utils.image_validator import validate_image_stream, ImageValidationError
from ml.scripts.inference import get_classifier, ModelUnavailableError

analysis_bp = Blueprint("analysis", __name__, url_prefix="/api/analysis")


@analysis_bp.route("/predict", methods=["POST"])
@login_required
@limiter.limit("20 per minute")
def predict_image():
    """Receives an uploaded image, executes MobileNetV2 inference, and stores analysis record."""
    if "image" not in request.files:
        return error_response("No image file provided in request.", status_code=400)

    file = request.files["image"]
    if not file or not file.filename:
        return error_response("No selected file.", status_code=400)

    raw_client_filename = secure_filename(file.filename) or "uploaded_image"

    # 1. Multi-Layer Image Security Validation
    try:
        pil_img, metadata, file_size_bytes = validate_image_stream(
            file.stream, original_filename=raw_client_filename
        )
    except ImageValidationError as err:
        return error_response(err.message, status_code=err.status_code)

    # 2. Persist Upload with Cryptographic UUID Filename (prevents traversal & collision)
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_extension = "jpg" if metadata["format"] == "JPEG" else "png"
    stored_filename = f"{uuid.uuid4().hex}.{file_extension}"
    target_path = upload_dir / stored_filename

    # Save original bytes safely
    file.seek(0)
    file.save(str(target_path))

    # 3. Model Inference Execution
    classifier = get_classifier(current_app.config["MODEL_PATH"])
    
    start_time = time.perf_counter()
    pred_result = classifier.predict(pil_img)
    processing_time_ms = int((time.perf_counter() - start_time) * 1000)

    # 4. Optional Grad-CAM Heatmap Generation
    gradcam_filename: Optional[str] = None
    try:
        heatmap_array = classifier.generate_gradcam(pil_img)
        if heatmap_array is not None:
            gradcam_filename = f"gradcam_{uuid.uuid4().hex}.png"
            heatmap_img = Image.fromarray(heatmap_array)
            heatmap_img.save(str(upload_dir / gradcam_filename))
    except Exception as e:
        current_app.logger.warning(f"Grad-CAM generation failed: {e}")

    # 5. Persist Record to Database
    record = AnalysisHistory(
        user_id=current_user.id,
        prediction=pred_result["prediction"],
        confidence=pred_result["confidence"],
        filename_display=raw_client_filename,
        filename_stored=stored_filename,
        file_size_bytes=file_size_bytes,
        image_format=metadata["format"],
        image_width=metadata["dimensions"][0],
        image_height=metadata["dimensions"][1],
        image_mode=metadata["mode"],
        has_exif=metadata["has_exif"],
        raw_score=pred_result["raw_score"],
        gradcam_path=gradcam_filename,
        processing_time_ms=processing_time_ms,
    )
    db.session.add(record)
    db.session.commit()

    response_data = record.to_dict()
    response_data["prediction_label"] = pred_result.get("prediction_label")
    response_data["scope_disclaimer"] = pred_result.get("scope_disclaimer")
    response_data["calibrated_score"] = pred_result.get("calibrated_score")
    response_data["model_version"] = pred_result.get("model_version")
    response_data["temperature"] = pred_result.get("temperature")
    response_data["reliability_status"] = pred_result.get("reliability_status")
    response_data["reliability_reason"] = pred_result.get("reliability_reason")
    response_data["face_count"] = pred_result.get("face_count")

    return success_response(
        data=response_data,
        message="Analysis complete. This is an estimate, not proof of authenticity.",
        status_code=200,
    )


@analysis_bp.route("/history", methods=["GET"])
@login_required
def get_history():
    """Lists the authenticated user's analysis history with pagination."""
    try:
        page = max(1, int(request.args.get("page", 1)))
        per_page = min(100, max(1, int(request.args.get("per_page", 20))))
    except ValueError:
        return error_response("Invalid pagination parameters.", status_code=400)

    stmt = (
        db.select(AnalysisHistory)
        .filter_by(user_id=current_user.id)
        .order_by(AnalysisHistory.created_at.desc())
    )
    pagination = db.paginate(stmt, page=page, per_page=per_page, error_out=False)

    items = [
        {
            "id": item.id,
            "prediction": item.prediction,
            "confidence": round(item.confidence, 4),
            "filename_display": item.filename_display,
            "created_at": item.created_at.isoformat() if item.created_at else None,
        }
        for item in pagination.items
    ]

    return success_response(
        data={
            "items": items,
            "page": pagination.page,
            "per_page": pagination.per_page,
            "total": pagination.total,
            "pages": pagination.pages,
        },
        message=None,
        status_code=200,
    )


@analysis_bp.route("/history/<int:record_id>", methods=["GET"])
@login_required
def get_history_detail(record_id: int):
    """Retrieves full analysis detail ensuring user ownership."""
    record = db.session.get(AnalysisHistory, record_id)
    if not record:
        return error_response("Analysis record not found.", status_code=404)

    if record.user_id != current_user.id:
        return error_response("Forbidden. You do not have permission to view this record.", status_code=403)

    return success_response(data=record.to_dict(), message=None, status_code=200)


@analysis_bp.route("/history/<int:record_id>", methods=["DELETE"])
@login_required
def delete_history_record(record_id: int):
    """Deletes an analysis record and its disk image files ensuring user ownership."""
    record = db.session.get(AnalysisHistory, record_id)
    if not record:
        return error_response("Analysis record not found.", status_code=404)

    if record.user_id != current_user.id:
        return error_response("Forbidden. You do not have permission to delete this record.", status_code=403)

    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    if record.filename_stored:
        (upload_dir / record.filename_stored).unlink(missing_ok=True)
    if record.gradcam_path:
        (upload_dir / record.gradcam_path).unlink(missing_ok=True)

    db.session.delete(record)
    db.session.commit()

    return success_response(data=None, message="Analysis record deleted.", status_code=200)


@analysis_bp.route("/image/<path:filename>", methods=["GET"])
@login_required
def serve_image(filename: str):
    """Securely serves an uploaded or gradcam image belonging to the user."""
    # Find matching record to ensure ownership
    record = db.session.execute(
        db.select(AnalysisHistory).where(
            (AnalysisHistory.filename_stored == filename) | (AnalysisHistory.gradcam_path == filename)
        )
    ).scalar_one_or_none()

    if not record:
        return error_response("Image file not found.", status_code=404)

    if record.user_id != current_user.id:
        return error_response("Forbidden. You do not have permission to view this file.", status_code=403)

    return send_from_directory(current_app.config["UPLOAD_FOLDER"], filename)
