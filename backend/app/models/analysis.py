"""
analysis.py — AnalysisHistory SQLAlchemy Model.

Tracks image analysis results, metadata, and user associations.
"""

from datetime import datetime, timezone
from typing import Dict, Any, Optional

from backend.app.extensions import db


class AnalysisHistory(db.Model):
    """Stores metadata and prediction output for an uploaded image."""
    __tablename__ = "analysis_history"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    prediction = db.Column(db.String(20), nullable=False)  # 'REAL', 'FAKE', 'UNCERTAIN'
    confidence = db.Column(db.Float, nullable=False)       # 0.0 to 1.0
    filename_display = db.Column(db.String(255), nullable=False)
    filename_stored = db.Column(db.String(255), nullable=False)
    file_size_bytes = db.Column(db.Integer, nullable=False)
    image_format = db.Column(db.String(10), nullable=False)  # JPEG, PNG
    image_width = db.Column(db.Integer, nullable=False)
    image_height = db.Column(db.Integer, nullable=False)
    image_mode = db.Column(db.String(10), nullable=False)    # RGB, RGBA, L
    has_exif = db.Column(db.Boolean, default=False, nullable=False)
    raw_score = db.Column(db.Float, nullable=True)          # Sigmoid output before thresholding
    gradcam_path = db.Column(db.String(255), nullable=True) # Relative path to Grad-CAM heatmap
    processing_time_ms = db.Column(db.Integer, nullable=True)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    # Relationship back to User
    user = db.relationship("User", back_populates="analyses")

    def to_dict(self) -> Dict[str, Any]:
        """Serializes analysis record to match API specification."""
        return {
            "id": self.id,
            "prediction": self.prediction,
            "confidence": round(self.confidence, 4),
            "filename_display": self.filename_display,
            "filename_stored": self.filename_stored,
            "metadata": {
                "format": self.image_format,
                "dimensions": [self.image_width, self.image_height],
                "file_size_bytes": self.file_size_bytes,
                "mode": self.image_mode,
                "has_exif": self.has_exif,
            },
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "raw_score": round(self.raw_score, 4) if self.raw_score is not None else None,
            "gradcam_path": self.gradcam_path,
            "processing_time_ms": self.processing_time_ms,
        }

    def __repr__(self) -> str:
        return f"<AnalysisHistory id={self.id} user_id={self.user_id} prediction='{self.prediction}' confidence={self.confidence}>"
